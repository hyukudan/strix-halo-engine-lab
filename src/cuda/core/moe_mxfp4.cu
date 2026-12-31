#include "strix/cuda/moe_mxfp4.hpp"
#include "strix/env_flags.hpp"
#include "strix/moe/declared_exp.hpp"
#include "moe_microscaled_r1.cuh"
#include <cuda_fp16.h>
#include <type_traits>

namespace strix::cuda::core {
namespace {
using namespace ::strix::moe_core::microscaled_r1::cuda_body;
using Operand = packed::PackedOperand<packed::MatrixFormat::mxfp4>;

// Encode the selected device pass in kernel metadata. Numeric binary/PTX
// versions cannot distinguish generic 120 from 120a, including after JIT.
// Never launch this kernel or cache its attributes across devices.
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
__global__ void __launch_bounds__(128) fast_image_marker() {}
#else
__global__ void __launch_bounds__(64) fast_image_marker() {}
#endif

bool valid_act_range(const Mxfp4Routes& v) {
    return !v.act_capacity || (v.entry_end <= v.entries && v.entry_begin < v.entry_end &&
                               v.entry_end - v.entry_begin <= v.act_capacity);
}

bool mxfp4_fast_pipe_enabled() {
    static const bool enabled = ::strix::envcfg::strict_flag("STRIX_CUDA_MXFP4_FAST_PIPE", true);
    return enabled;
}

struct Plane {
    const unsigned char *codes, *scales;
};

__device__ unsigned act_row(Mxfp4Routes v, unsigned entry) {
    return v.act_capacity ? entry - v.entry_begin : v.slots[entry];
}

template<bool Gate>
__device__ void store(Mxfp4Routes v, unsigned entry, unsigned out, float a, float b) {
    const unsigned slot = v.slots[entry];
    if constexpr (Gate)
        v.act[act_row(v, entry) * v.inter + out] = moe::declared_math::swiglu_clamped(a, b, v.limit);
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
            const float* x = Single ? (Gate ? v.input : v.act) : Gate ? v.input + v.rows[first+t] * k : v.act + act_row(v, first+t) * k;
            const float* pair = x + i;
            const bool full = i + 1U < k;
            const float2 activation = full && reinterpret_cast<uintptr_t>(pair) % alignof(float2) == 0U
                ? *reinterpret_cast<const float2*>(pair)
                : make_float2(pair[0], full ? pair[1] : 0.f);
#pragma unroll
            for (unsigned p = 0; p < (Gate && !Single ? 2 : 1); ++p) {
                const float lo = fmaf(weight[p].x, activation.x, sum[p][t]);
                sum[p][t] = full ? fmaf(weight[p].y, activation.y, lo) : lo;
            }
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
__device__ unsigned expand4(unsigned short value) {
    unsigned x = value;
    x = (x | (x << 8)) & 0x00ff00ffU;
    return ((x | (x << 4)) & 0x0f0f0f0fU) << 2;
}

__device__ void quantize(const float* x, unsigned i, unsigned t, unsigned (&b)[2], unsigned& sb) {
    const unsigned mask = 15U << (threadIdx.x & 28U);
    float amax = 0, vals[8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        vals[j] = x[i + 4*t + j%4 + 16*(j/4)];
        amax = fmaxf(amax, fabsf(vals[j]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
    sb = min(254U, max(1U, (__float_as_uint(amax / 448.f) + 0x7fffffU) >> 23));
    b[0] = b[1] = 0;
    // scale = 2^(sb - 127) is an exact power of two. Multiply by 2^(127 - sb) instead of
    // dividing per element; bit-identical to vals[j] / scale across all E4M3FN representables.
    const float inv_scale = (sb < 254U) ? __uint_as_float((254U - sb) << 23) : __uint_as_float(1U << 23);
#pragma unroll
    for (unsigned j = 0; j < 8; j += 2) {
        unsigned short pair;
        float v0 = vals[j], v1 = vals[j + 1];
        if (sb == 254U) { v0 *= 0.5f; v1 *= 0.5f; }
        asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(pair) : "f"(v1 * inv_scale), "f"(v0 * inv_scale));
        b[j/4] |= unsigned(pair) << (8*(j%4));
    }
}

__device__ unsigned expand4(const unsigned char* ptr) {
    return expand4(*reinterpret_cast<const unsigned short*>(ptr));
}

// Each lane loads one K32 slice. Broadcast slice u within the four-lane
// row and take the same 16 bits as the scalar MMA operand loader.
__device__ unsigned slice4(unsigned a, unsigned b, unsigned u, unsigned t) {
    const unsigned lo = __shfl_sync(0xffffffffU, a, u, 4);
    const unsigned hi = __shfl_sync(0xffffffffU, b, u, 4);
    return expand4(static_cast<unsigned short>(__byte_perm(lo, hi, 0x10U + 0x22U*t)));
}

// Place both code matrices before the byte scales so that down codes
// remain word aligned even when the input has an odd number of 64s.
struct PackedRows {
    unsigned char *codes, *scales;
};

template<bool Gate>
__device__ PackedRows packed_rows(Mxfp4Routes v) {
    const size_t input = size_t(v.input_rows)*v.hidden;
    const size_t offset = Gate ? 0 : input;
    return {v.packed_x + offset, v.packed_x + input + size_t(v.act_capacity ? v.act_capacity : v.entries)*v.inter + offset/32};
}

template<bool Gate, bool Packed, bool Vector, unsigned Tiles = 1, unsigned U = Vector ? 4 : 1>
__device__ void mma_tile(Mxfp4Routes v, Plane w, unsigned first, unsigned end, unsigned out) {
    const unsigned k = Gate ? v.hidden : v.inter;
    const unsigned g = (threadIdx.x / 4) % 8, t = threadIdx.x % 4;
    unsigned row[Tiles];
#pragma unroll
    for (unsigned m = 0; m < Tiles; ++m) {
        const unsigned entry = min(first + 8*m + g, end - 1);
        row[m] = Gate ? v.rows[entry] : act_row(v, entry);
    }
    float acc[Tiles][2][4]{};
    // Two adjacent vector loads (U=8) cover a 128-byte code row segment with full
    // GDDR7 Little's Law concurrency; U=4 serves 128-aligned widths and multi-tile M.
    for (unsigned base = 0; base < k; base += 32*U) {
        uint4 codes[Gate ? 2 : 1][2][Vector ? U/4 : 1];
        unsigned scales[Gate ? 2 : 1][Vector ? U/4 : 1];
        if constexpr (Vector) {
#pragma unroll
            for (unsigned p = 0; p < (Gate ? 2 : 1); ++p) {
                const auto* a = w.codes + p*v.hidden*v.inter + ((out+g)*k + base)/2 + t*16;
                const unsigned scale = 2*p*v.hidden*v.inter + (out+g+(t%2)*8)*k + base;
#pragma unroll
                for (unsigned j = 0; j < U/4; ++j) {
                    scales[p][j] = __ldg(reinterpret_cast<const unsigned*>(w.scales + scale/32 + 4*j));
                    codes[p][0][j] = __ldg(reinterpret_cast<const uint4*>(a + 64*j));
                    codes[p][1][j] = __ldg(reinterpret_cast<const uint4*>(a + 4*k + 64*j));
                }
            }
        }
#pragma unroll
        for (unsigned u = 0; u < U; ++u) {
            const unsigned i = base + 32*u;
            unsigned b[Tiles][2], sb[Tiles];
#pragma unroll
            for (unsigned m = 0; m < Tiles; ++m) {
                if constexpr (Packed) {
                    const auto data = packed_rows<Gate>(v);
                    const size_t pos = size_t(row[m])*k + i;
                    const auto* words = reinterpret_cast<const unsigned*>(data.codes + pos);
                    b[m][0] = __ldg(words + t);
                    b[m][1] = __ldg(words + t + 4);
                    sb[m] = __ldg(data.scales + pos/32);
                } else quantize((Gate ? v.input : v.act) + size_t(row[m])*k, i, t, b[m], sb[m]);
            }
#pragma unroll
            for (unsigned p = 0; p < (Gate ? 2 : 1); ++p) {
                const unsigned pos = 2*p*v.hidden*v.inter + (out+g)*k + i;
                const auto* a = w.codes + pos/2 + 2*t;
                const unsigned sa = Vector ? (scales[p][u/4] >> (8*(u%4))) & 255U : w.scales[(pos + (t%2)*8*k)/32];
                unsigned frag[4];
                if constexpr (Vector) {
#pragma unroll
                    for (unsigned h = 0; h < 2; ++h) {
                        const uint4 q = codes[p][h][u/4];
                        frag[h] = slice4(q.x, q.y, u%4, t);
                        frag[h+2] = slice4(q.z, q.w, u%4, t);
                    }
                } else {
                    frag[0] = expand4(a);
                    frag[1] = expand4(a+4*k);
                    frag[2] = expand4(a+8);
                    frag[3] = expand4(a+4*k+8);
                }
                // Reuse one decoded weight fragment across all eight-row
                // slices, retaining the original K order in each accumulator.
#pragma unroll
                for (unsigned m = 0; m < Tiles; ++m) {
                    auto& c = acc[m][p];
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
                                 ".f32.e2m1.e4m3.f32.ue8m0 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                                 : "r"(frag[0]), "r"(frag[1]), "r"(frag[2]), "r"(frag[3]),
                                   "r"(b[m][0]), "r"(b[m][1]), "r"(sa), "r"(sb[m]));
                }
            }
        }
    }
#pragma unroll
    for (unsigned m = 0; m < Tiles; ++m)
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned dst = first + 8*m + 2*t + j%2;
            if (dst < end) store<Gate>(v, dst, out+g+8*(j/2), acc[m][0][j], acc[m][1][j]);
        }
}
#endif

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
template<bool Gate>
__device__ void pack_one(Mxfp4Routes v, unsigned entry) {
    const unsigned row = Gate ? entry : act_row(v, entry);
    const unsigned k = Gate ? v.hidden : v.inter;
    const float* x = (Gate ? v.input : v.act) + size_t(row)*k;
    const auto data = packed_rows<Gate>(v);
    const unsigned t = threadIdx.x % 4;
    for (unsigned i = threadIdx.x/4*32; i < k; i += blockDim.x*8) {
        unsigned b[2], sb;
        quantize(x, i, t, b, sb);
        const size_t pos = size_t(row)*k + i;
        auto* words = reinterpret_cast<unsigned*>(data.codes + pos);
        words[t] = b[0];
        words[t+4] = b[1];
        if (!t) data.scales[pos/32] = static_cast<unsigned char>(sb);
    }
}
#endif

// Only selected groups have valid activations. Multiple blocks cover a
// popular expert without reading uninitialized rows of another subset.
__global__ void pack_subset(const __grid_constant__ Mxfp4Subset v) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const unsigned group = v.index[blockIdx.y];
    if (group >= *v.counts) return;
    for (unsigned i = v.begins[group] + blockIdx.x; i < v.begins[group+1]; i += gridDim.x)
        pack_one<false>(v, i);
#else
    __trap();
#endif
}

// Four lanes per 32 values, identical to the inline MMA operand.
// Only down rows belonging to the currently resident range are ready.
template<bool Gate>
__global__ void pack_rows(Mxfp4Routes v) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const unsigned entry = v.entry_begin + blockIdx.x;
    if constexpr (!Gate) {
        if (v.first >= *v.counts || entry < v.begins[v.first] ||
            entry >= v.begins[min(*v.counts, v.first + v.groups)]) return;
    }
    pack_one<Gate>(v, entry);
#else
    __trap();
#endif
}

template<bool Gate, bool Fast, bool Packed = false, bool Direct = false, bool DecodePacked = false,
         class View = Mxfp4Routes, bool VecPipe = false>
__global__ void grouped(const __grid_constant__ View v) {
    unsigned group = v.first + blockIdx.y;
    if constexpr (std::is_same_v<View, Mxfp4Subset>) group = v.index[blockIdx.y];
    unsigned offset = 0;
    if constexpr (Packed) {
        // Prefix floor(begin/8) + group reserves at least ceil(length/8)
        // tiles per expert. Invert it without a host count read or atomics.
        group = v.first;
        unsigned hi = min(*v.counts, v.first + v.groups);
        if (group >= hi) return;
        const unsigned tile = blockIdx.y + max(v.entry_begin, v.begins[group])/8 + group;
        while (group + 1 < hi) {
            const unsigned mid = (group + hi)/2;
            if (max(v.entry_begin, v.begins[mid])/8 + mid <= tile) group = mid;
            else hi = mid;
        }
        const unsigned begin = max(v.entry_begin, v.begins[group]);
        offset = begin - v.begins[group] + 8*(tile - group - begin/8);
        if (v.begins[group] + offset >= v.begins[group+1]) return;
    }
    if (group >= *v.counts) return;
    unsigned slot = 0;
    if constexpr (!Direct) {
        const unsigned id = v.experts[group];
        slot = v.slot_of ? unsigned(v.slot_of[id]) : id;
    }
    const unsigned size = v.hidden * v.inter;
    const auto* base = v.arena + size_t(slot) * 3 * Operand::row_bytes(size);
    Plane w{base + (Gate ? 0 : size/2), base + 3*size/2 + (Gate ? 0 : size/32)};
    const unsigned out = (blockIdx.x * 4 + threadIdx.x/32) * (Fast ? 16 : 1);
    if constexpr (!Packed) {
        if (v.act_capacity) offset = max(v.begins[group], v.entry_begin) - v.begins[group];
    }
    const unsigned end = v.act_capacity ? min(v.entry_end, v.begins[group+1]) : v.begins[group+1];
    for (unsigned i = v.begins[group] + offset; i < end; i += 8) {
        if constexpr (Fast) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
            if constexpr (std::is_same_v<View, Mxfp4Subset>) {
                if (end-i > 8 && end-i <= 32) {
                    if (end-i <= 16) mma_tile<Gate,true,true,2,4>(v, w, i, end, out);
                    else mma_tile<Gate,true,true,4,4>(v, w, i, end, out);
                    return;
                }
                mma_tile<Gate,true,true,1,8>(v, w, i, end, out);
            } else if constexpr (DecodePacked && VecPipe) {
                if (end-i > 8 && end-i <= 32) {
                    if (end-i <= 16) mma_tile<Gate,true,true,2,4>(v, w, i, end, out);
                    else mma_tile<Gate,true,true,4,4>(v, w, i, end, out);
                    return;
                }
                if (((Gate ? v.hidden : v.inter) & 255U) == 0U) mma_tile<Gate,true,true,1,8>(v, w, i, end, out);
                else mma_tile<Gate,true,true,1,4>(v, w, i, end, out);
            } else if constexpr (VecPipe) {
                if constexpr (!Packed) {
                    if (end-i > 8 && end-i <= 32) {
                        if (end-i <= 16) mma_tile<Gate,false,true,2,4>(v, w, i, end, out);
                        else mma_tile<Gate,false,true,4,4>(v, w, i, end, out);
                        return;
                    }
                }
                if (((Gate ? v.hidden : v.inter) & 255U) == 0U) mma_tile<Gate, Packed || DecodePacked, true, 1, 8>(v, w, i, end, out);
                else mma_tile<Gate, Packed || DecodePacked, true, 1, 4>(v, w, i, end, out);
            } else mma_tile<Gate, Packed || DecodePacked, DecodePacked>(v, w, i, end, out);
            if constexpr (Packed) return;
#else
            __trap();
#endif
        } else if (end-i == 1) fma_tile<Gate,1>(v, w, i, end, out);
        else fma_tile<Gate,8>(v, w, i, end, out);
    }
}
} // namespace

cudaError_t check_mxfp4_fast_image() {
    cudaFuncAttributes attr{};
    const auto status = cudaFuncGetAttributes(&attr, fast_image_marker);
    if (status == cudaErrorNoKernelImageForDevice || status == cudaErrorInvalidDeviceFunction)
        return cudaErrorNotSupported;
    if (status != cudaSuccess) return status;
    return attr.maxThreadsPerBlock == 128 ? cudaSuccess : cudaErrorNotSupported;
}

// The input is independent of route residency. Pack it once after export,
// then reuse it for both the resident and the remaining contributions.
cudaError_t pack_mxfp4_decode_input(Mxfp4Routes v, cudaStream_t st) {
    if (!v.input || !v.input_rows || !v.entries || !v.packed_x ||
        reinterpret_cast<uintptr_t>(v.packed_x)%4 || !v.hidden || v.hidden%64 ||
        !v.inter || v.inter%128 || v.hidden%128 || v.first || v.entry_begin || v.act_capacity)
        return cudaErrorInvalidValue;
    if (auto status = check_mxfp4_fast_image(); status != cudaSuccess) return status;
    pack_rows<true><<<v.input_rows,128,0,st>>>(v);
    return cudaGetLastError();
}

cudaError_t enqueue_mxfp4_subset(const Mxfp4Subset& v, cudaStream_t st) {
    if (!v.groups || v.groups > Mxfp4Subset::capacity || !v.decode_input_ready ||
        !v.packed_x || !v.entries || !v.input_rows || v.act_capacity || v.first || v.entry_begin ||
        !v.hidden || !v.inter || v.hidden%256 || v.inter%256 || reinterpret_cast<uintptr_t>(v.arena)%16)
        return cudaErrorInvalidValue;
    if (auto status = check_mxfp4_fast_image(); status != cudaSuccess) return status;
    const bool pipe = mxfp4_fast_pipe_enabled();
    if (pipe) grouped<true,true,false,false,true,Mxfp4Subset,true><<<dim3(v.inter/64,v.groups),128,0,st>>>(v);
    else grouped<true,true,false,false,true,Mxfp4Subset,false><<<dim3(v.inter/64,v.groups),128,0,st>>>(v);
    if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    pack_subset<<<dim3(4,v.groups),128,0,st>>>(v);
    if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    if (pipe) grouped<false,true,false,false,true,Mxfp4Subset,true><<<dim3(v.hidden/64,v.groups),128,0,st>>>(v);
    else grouped<false,true,false,false,true,Mxfp4Subset,false><<<dim3(v.hidden/64,v.groups),128,0,st>>>(v);
    return cudaGetLastError();
}

cudaError_t enqueue_mxfp4_stage(Mxfp4Routes v, cudaStream_t st, bool fast, bool gate, bool direct) {
    if (!v.arena || !v.hidden || !v.inter || v.hidden%64 || v.inter%64 ||
        !v.counts || !v.begins || !v.slots || !v.act || (!direct && !v.experts) ||
        (gate ? (!v.input || !v.rows) : !v.raw) || !valid_act_range(v) || v.first == ~0U)
        return cudaErrorInvalidValue;
    if (fast) {
        if (auto status = check_mxfp4_fast_image(); status != cudaSuccess) return status;
    }
    const unsigned blocks = (gate ? v.inter : v.hidden) / (fast ? 64 : 4);
    const bool vec_pipe = fast && mxfp4_fast_pipe_enabled() &&
                          (v.hidden % 128U == 0U) && (v.inter % 128U == 0U) &&
                          (reinterpret_cast<uintptr_t>(v.arena) % 16U == 0U);
    if (gate) {
        if (direct) {
            if (vec_pipe) grouped<true,true,false,true,false,Mxfp4Routes,true><<<blocks,128,0,st>>>(v);
            else if (fast) grouped<true,true,false,true><<<blocks,128,0,st>>>(v);
            else grouped<true,false,false,true><<<blocks,128,0,st>>>(v);
        } else {
            if (vec_pipe) grouped<true,true,false,false,false,Mxfp4Routes,true><<<blocks,128,0,st>>>(v);
            else if (fast) grouped<true,true><<<blocks,128,0,st>>>(v);
            else grouped<true,false><<<blocks,128,0,st>>>(v);
        }
    } else {
        if (direct) {
            if (vec_pipe) grouped<false,true,false,true,false,Mxfp4Routes,true><<<blocks,128,0,st>>>(v);
            else if (fast) grouped<false,true,false,true><<<blocks,128,0,st>>>(v);
            else grouped<false,false,false,true><<<blocks,128,0,st>>>(v);
        } else {
            if (vec_pipe) grouped<false,true,false,false,false,Mxfp4Routes,true><<<blocks,128,0,st>>>(v);
            else if (fast) grouped<false,true><<<blocks,128,0,st>>>(v);
            else grouped<false,false><<<blocks,128,0,st>>>(v);
        }
    }
    return cudaGetLastError();
}

cudaError_t enqueue_mxfp4_squared_stage(Mxfp4Routes v, cudaStream_t st, bool first) {
    if (!v.hidden || !v.inter || v.hidden % 64 || v.inter % 64 || v.hidden > UINT32_MAX / v.inter ||
        !v.arena || !v.input || !v.act || (!first && !v.raw) || !(v.limit >= 0)) return cudaErrorInvalidValue;
    if (first) two_matrix_row<true><<<v.inter/4,128,0,st>>>(v);
    else two_matrix_row<false><<<v.hidden/4,128,0,st>>>(v);
    return cudaGetLastError();
}

cudaError_t enqueue_mxfp4_squared_row(Mxfp4Routes v, cudaStream_t st) {
    if (!v.raw) return cudaErrorInvalidValue;
    if (auto status = enqueue_mxfp4_squared_stage(v, st, true); status != cudaSuccess) return status;
    return enqueue_mxfp4_squared_stage(v, st, false);
}

cudaError_t enqueue_mxfp4(Mxfp4Routes v, cudaStream_t st, bool fast) {
    if (!v.groups || !v.hidden || !v.inter || v.hidden%64 || v.inter%64 || !v.input)
        return cudaErrorInvalidValue;
    if (!valid_act_range(v)) return cudaErrorInvalidValue;
    if (fast) {
        if (auto status = check_mxfp4_fast_image(); status != cudaSuccess) return status;
    }
    const bool pipe = mxfp4_fast_pipe_enabled();
    const bool vec_aligned = pipe && (v.hidden % 128U == 0U) && (v.inter % 128U == 0U) &&
                             (reinterpret_cast<uintptr_t>(v.arena) % 16U == 0U);
    if (fast && v.decode_input_ready) {
        if (!v.packed_x || !v.entries || !v.input_rows || v.act_capacity || v.first || v.entry_begin ||
            v.hidden%128 || v.inter%128 || reinterpret_cast<uintptr_t>(v.arena)%16)
            return cudaErrorInvalidValue;
        // One group per expert. Keep the eight-entry loop for repeated routes.
        if (pipe) grouped<true,true,false,false,true,Mxfp4Routes,true><<<dim3(v.inter/64,v.groups),128,0,st>>>(v);
        else grouped<true,true,false,false,true><<<dim3(v.inter/64,v.groups),128,0,st>>>(v);
        if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
        pack_rows<false><<<v.entries,128,0,st>>>(v);
        if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
        if (pipe) grouped<false,true,false,false,true,Mxfp4Routes,true><<<dim3(v.hidden/64,v.groups),128,0,st>>>(v);
        else grouped<false,true,false,false,true><<<dim3(v.hidden/64,v.groups),128,0,st>>>(v);
        return cudaGetLastError();
    }
    if (fast && v.packed_x) {
        const unsigned count = v.act_capacity ? v.entry_end - v.entry_begin : v.entries;
        const unsigned tiles = v.groups + (count + 7)/8;
        if (!v.entries || !v.input_rows || tiles > 65535 || reinterpret_cast<uintptr_t>(v.packed_x)%4) return cudaErrorInvalidValue;
        if (!v.first && !v.entry_begin) {
            pack_rows<true><<<v.input_rows,128,0,st>>>(v);
            if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
        }
        if (vec_aligned) grouped<true,true,true,false,false,Mxfp4Routes,true><<<dim3(v.inter/64,tiles),128,0,st>>>(v);
        else grouped<true,true,true><<<dim3(v.inter/64,tiles),128,0,st>>>(v);
        if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
        pack_rows<false><<<count,128,0,st>>>(v);
        if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
        if (vec_aligned) grouped<false,true,true,false,false,Mxfp4Routes,true><<<dim3(v.hidden/64,tiles),128,0,st>>>(v);
        else grouped<false,true,true><<<dim3(v.hidden/64,tiles),128,0,st>>>(v);
        return cudaGetLastError();
    }
    const unsigned tile = fast ? 64 : 4;
    const dim3 gate(v.inter/tile, v.groups), down(v.hidden/tile, v.groups);
    if (fast && vec_aligned) grouped<true,true,false,false,false,Mxfp4Routes,true><<<gate,128,0,st>>>(v);
    else if (fast) grouped<true,true><<<gate,128,0,st>>>(v);
    else grouped<true,false><<<gate,128,0,st>>>(v);
    if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    if (fast && vec_aligned) grouped<false,true,false,false,false,Mxfp4Routes,true><<<down,128,0,st>>>(v);
    else if (fast) grouped<false,true><<<down,128,0,st>>>(v);
    else grouped<false,false><<<down,128,0,st>>>(v);
    return cudaGetLastError();
}

namespace {

__global__ void publish_subset_routes_kernel(
    Mxfp4Routes v,
    const std::uint8_t* const* gpu_ptrs,
    const std::uint8_t* const* vram_ptrs,
    const std::uint32_t* abort_flag,
    unsigned experts,
    std::uint32_t seq,
    SubsetRouteMailbox* mailbox) {
    __shared__ unsigned s_ids[SubsetRouteMailbox::kMaxExperts];
    __shared__ unsigned s_count;
    __shared__ unsigned s_err;
    if (!threadIdx.x) {
        const unsigned aborted = abort_flag ? *abort_flag : 0U;
        const unsigned count = *v.counts;
        const bool bad = aborted != 0U || count == 0U || count > v.groups || count > SubsetRouteMailbox::kMaxExperts;
        s_count = bad ? 0U : count;
        s_err = bad ? 1U : 0U;
    }
    __syncthreads();
    const unsigned n = s_count;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) {
        const unsigned id = v.experts[j];
        s_ids[j] = id;
        if (id >= experts) atomicOr(&s_err, 2U);
        else mailbox->ids[j] = id;
    }
    __syncthreads();
    if (!threadIdx.x) {
        unsigned vram_misses = 0U;
        unsigned io_misses = 0U;
        if (s_err == 0U) {
            for (unsigned j = 0; j < n; ++j) {
                const unsigned id = s_ids[j];
                if (vram_ptrs && vram_ptrs[id] == nullptr) ++vram_misses;
                if (gpu_ptrs[id] == nullptr) mailbox->io_miss_groups[io_misses++] = j;
            }
        }
        mailbox->count = n;
        mailbox->vram_misses = vram_misses;
        mailbox->io_misses = io_misses;
        mailbox->error = s_err;
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&mailbox->seq), "r"(seq) : "memory");
    }
}

template<bool Gate, bool Fast, bool VecPipe = false, bool Packed = false>
__global__ void grouped_ptrs_kernel(
    const __grid_constant__ Mxfp4Routes v,
    const std::uint8_t* const* expert_ptrs,
    unsigned experts,
    const std::uint32_t* abort_flag) {
    if (abort_flag && *abort_flag) return;
    const unsigned count = *v.counts;
    const unsigned group = v.first + blockIdx.y;
    if (group >= count || count > v.groups) return;
    const unsigned id = v.experts[group];
    if (id >= experts) return;
    const auto* base = expert_ptrs[id];
    if (!base) return;
    const unsigned size = v.hidden * v.inter;
    Plane w{base + (Gate ? 0 : size/2), base + 3*size/2 + (Gate ? 0 : size/32)};
    const unsigned out = (blockIdx.x * 4 + threadIdx.x/32) * (Fast ? 16 : 1);
    const unsigned end = v.begins[group + 1];
    for (unsigned i = v.begins[group]; i < end; i += 8) {
        if constexpr (Fast) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
            if constexpr (VecPipe) {
                if ((reinterpret_cast<std::uintptr_t>(base) & 15U) == 0U) {
                    if (end - i > 8U && end - i <= 32U) {
                        if (end - i <= 16U) mma_tile<Gate, Packed, true, 2, 4>(v, w, i, end, out);
                        else mma_tile<Gate, Packed, true, 4, 4>(v, w, i, end, out);
                        return;
                    }
                    if (((Gate ? v.hidden : v.inter) & 255U) == 0U) mma_tile<Gate, Packed, true, 1, 8>(v, w, i, end, out);
                    else mma_tile<Gate, Packed, true, 1, 4>(v, w, i, end, out);
                } else {
                    mma_tile<Gate, Packed, false>(v, w, i, end, out);
                }
            } else {
                mma_tile<Gate, false, false>(v, w, i, end, out);
            }
#else
            __trap();
#endif
        } else if (end - i == 1) {
            fma_tile<Gate, 1>(v, w, i, end, out);
        } else {
            fma_tile<Gate, 8>(v, w, i, end, out);
        }
    }
}

} // namespace

cudaError_t enqueue_mxfp4_subset_publish(
    Mxfp4Routes v,
    const std::uint8_t* const* gpu_ptrs,
    const std::uint8_t* const* vram_ptrs,
    const std::uint32_t* abort_flag,
    unsigned experts,
    std::uint32_t seq,
    SubsetRouteMailbox* mailbox,
    cudaStream_t st) {
    if (!gpu_ptrs || !mailbox || !v.experts || !v.counts || !experts || experts > SubsetRouteMailbox::kMaxExperts)
        return cudaErrorInvalidValue;
    publish_subset_routes_kernel<<<1, 128, 0, st>>>(v, gpu_ptrs, vram_ptrs, abort_flag, experts, seq, mailbox);
    return cudaGetLastError();
}

cudaError_t enqueue_mxfp4_ptrs(
    Mxfp4Routes v,
    const std::uint8_t* const* expert_ptrs,
    unsigned experts,
    const std::uint32_t* abort_flag,
    cudaStream_t st,
    bool fast) {
    if (!expert_ptrs || !v.groups || !v.hidden || !v.inter || v.hidden % 64 || v.inter % 64 ||
        !v.input || !experts || !v.counts || !v.experts || !v.begins || !v.rows ||
        !v.slots || !v.act || !v.raw || v.act_capacity || v.entry_begin || v.entry_end)
        return cudaErrorInvalidValue;
    if (fast) {
        if (auto status = check_mxfp4_fast_image(); status != cudaSuccess) return status;
    }
    const unsigned tile = fast ? 64 : 4;
    const dim3 gate(v.inter / tile, v.groups), down(v.hidden / tile, v.groups);
    const bool vec_pipe = fast && mxfp4_fast_pipe_enabled() &&
                          (v.hidden % 128U == 0U) && (v.inter % 128U == 0U);
    const bool decode_packed = vec_pipe && v.decode_input_ready && v.packed_x && v.entries &&
                               v.input_rows && !v.act_capacity && !v.first && !v.entry_begin &&
                               (reinterpret_cast<uintptr_t>(v.packed_x) % 4U == 0U);
    if (decode_packed) {
        grouped_ptrs_kernel<true, true, true, true><<<gate, 128, 0, st>>>(v, expert_ptrs, experts, abort_flag);
        if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
        pack_rows<false><<<v.entries, 128, 0, st>>>(v);
        if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
        grouped_ptrs_kernel<false, true, true, true><<<down, 128, 0, st>>>(v, expert_ptrs, experts, abort_flag);
        return cudaGetLastError();
    }
    if (vec_pipe) grouped_ptrs_kernel<true, true, true, false><<<gate, 128, 0, st>>>(v, expert_ptrs, experts, abort_flag);
    else if (fast) grouped_ptrs_kernel<true, true><<<gate, 128, 0, st>>>(v, expert_ptrs, experts, abort_flag);
    else grouped_ptrs_kernel<true, false><<<gate, 128, 0, st>>>(v, expert_ptrs, experts, abort_flag);
    if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
    if (vec_pipe) grouped_ptrs_kernel<false, true, true, false><<<down, 128, 0, st>>>(v, expert_ptrs, experts, abort_flag);
    else if (fast) grouped_ptrs_kernel<false, true><<<down, 128, 0, st>>>(v, expert_ptrs, experts, abort_flag);
    else grouped_ptrs_kernel<false, false><<<down, 128, 0, st>>>(v, expert_ptrs, experts, abort_flag);
    return cudaGetLastError();
}
} // namespace strix::cuda::core
