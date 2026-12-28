#pragma once
#include "strix/weight/formats/packed_four_device.hpp"
#ifdef STRIX_PACKED_ROWS_SM120
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#endif

namespace strix::weight {
// Each wave32 streams 1024 columns, including partial waves for K % 1024.
// Split matrices are stored as two consecutive [N,K/2] arrays.
template<bool Nv, int Rows>
__global__ void packed_four_tile(const uint4* packed, const void* scales,
                                 const __half* offsets, float multiplier,
                                 const float* input, float* output, unsigned width,
                                 unsigned parts, bool round=true) {
    unsigned lane = threadIdx.x % 32;
    unsigned n = gridDim.x * (blockDim.x / 32);
    unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    unsigned k = width / parts;
    float total[Rows]{};
    for (unsigned p=0; p<parts; ++p) {
        float sums[Rows]{};
        for (unsigned c=lane*32; c<k; c+=1024) {
            unsigned i = (p*n+row)*k+c;
            uint4 v = packed[i/32];
            unsigned words[] = {v.x,v.y,v.z,v.w};
            float offset = 0, scale = 0;
#ifdef STRIX_PACKED_ROWS_SM120
            float2 factors{};
            if constexpr (Nv) {
                auto pair=static_cast<const unsigned short*>(scales)[i/32];
                factors=__half22float2(__nv_cvt_fp8x2_to_halfraw2(pair,__NV_E4M3));
            }
#endif
            if constexpr (!Nv) {
                offset = __half2float(offsets[i/256]);
                scale = __half2float(static_cast<const __half*>(scales)[i/256]);
            }
#pragma unroll
            for (int j=0; j<32; ++j) {
                unsigned bits = words[j/8] >> (4*(j%8));
                float w;
                if constexpr (Nv) {
#ifndef STRIX_PACKED_ROWS_SM120
                    auto b = static_cast<const std::uint8_t*>(scales)[(i+j)/16];
#endif
#if defined(STRIX_PACKED_ROWS_SM120) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && __CUDACC_VER_MAJOR__ >= 13)
                    auto pair = static_cast<__nv_fp4x2_storage_t>(words[j/8] >> (8*((j%8)/2)));
                    __half2 h = __nv_cvt_fp4x2_to_halfraw2(pair,__NV_E2M1);
#ifdef STRIX_PACKED_ROWS_SM120
                    w = (j%2 ? __high2float(h) : __low2float(h))*(j<16 ? factors.x : factors.y)*multiplier;
#else
                    w = (j%2 ? __high2float(h) : __low2float(h))*scalar_float::e4m3(b)*multiplier;
#endif
#else
                    w = nvfp4_weight(bits&15,b,multiplier);
#endif
                } else {
                    // Finite FP16 metadata bounds the product well inside FP32.
#ifdef STRIX_PACKED_ROWS_SM120
                    w=__bfloat162float(__float2bfloat16_rn((float(bits&15)+offset)*scale));
#else
                    unsigned u=scalar_float::f2u((float(bits&15)+offset)*scale);
                    w=scalar_float::u2f((u+0x7fffU+((u>>16)&1U))&0xffff0000U);
#endif
                }
#pragma unroll
                for (int r=0; r<Rows; ++r) {
                    auto x=input+(blockIdx.y*Rows+r)*width+p*k+c;
                    float4 a=reinterpret_cast<const float4*>(x)[j/4];
                    float values[]={a.x,a.y,a.z,a.w};
                    sums[r] += w*values[j%4];
                }
            }
        }
#pragma unroll
        for (int r=0; r<Rows; ++r) {
            for (int d=16; d; d/=2) {
#if defined(__HIPCC__)
                sums[r] += __shfl_down(sums[r],d,32);
#else
                sums[r] += __shfl_down_sync(0xffffffffU,sums[r],d);
#endif
            }
            total[r] += sums[r];
        }
    }
    if (!lane)
        for (int r=0; r<Rows; ++r)
            output[(blockIdx.y*Rows+r)*n+row] = round ? scalar_float::bf16_round(total[r]) : total[r];
}
} // namespace strix::weight
