#pragma once
// Lightweight backend-neutral wave-32 / warp-32 reduction helpers.
// Header-only device inline helpers; emits zero __global__ kernels.

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace strix::core {

#if defined(__CUDACC__) || defined(__HIPCC__)

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
__device__ __forceinline__ float shfl_xor_dpp_rdna3(float v, int offset) {
    const int bits = __float_as_int(v);
    int res = bits;
    if (offset == 1) {
        res = __builtin_amdgcn_update_dpp(0, bits, 0xB1, 0xF, 0xF, false);
    } else if (offset == 2) {
        res = __builtin_amdgcn_update_dpp(0, bits, 0x4E, 0xF, 0xF, false);
    } else if (offset == 4) {
        res = __builtin_amdgcn_permlane16(bits, bits, 0x32107654, 0xBA98FEDC, false, false);
    } else if (offset == 8) {
        res = __builtin_amdgcn_permlane16(bits, bits, 0xFEDCBA98, 0x76543210, false, false);
    } else if (offset == 16) {
        res = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210, 0xFEDCBA98, false, false);
    }
    return __int_as_float(res);
}
#endif

__device__ __forceinline__ float warp_xor32(float v, int offset) {
#if defined(__CUDACC__)
    return __shfl_xor_sync(0xffffffffU, v, offset, 32);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return shfl_xor_dpp_rdna3(v, offset);
#else
    return __shfl_xor(v, offset, 32);
#endif
}

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += warp_xor32(v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_bcast32(float v, int src = 0) {
#if defined(__HIPCC__)
    return __shfl(v, src, 32);
#else
    return __shfl_sync(0xffffffffU, v, src);
#endif
}

// Block-wide sum over up to 1024 threads (32 warps of 32 lanes).
// `smem` must point to at least 32 floats of shared memory.
__device__ __forceinline__ float block_sum(float v, float *smem) {
    const unsigned tid = threadIdx.x;
    const unsigned w = tid >> 5;
    const unsigned l = tid & 31U;
    v = warp_sum32(v);
    if (l == 0U)
        smem[w] = v;
    __syncthreads();
    const unsigned n_warps = (blockDim.x + 31U) >> 5;
    if (w == 0U) {
        float val = (l < n_warps) ? smem[l] : 0.f;
        val = warp_sum32(val);
        if (l == 0U)
            smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

#endif

}  // namespace strix::core
