#pragma once

// FP32 add and multiply whose operands keep their source order in the machine code.
//
// When both operands of an add or a multiply are NaN, IEEE 754 returns one of them and leaves the choice to the
// implementation: the AMD VALU returns the first source operand's NaN (quieted). The compiler treats both operations as
// commutative and may swap the operands per kernel (register banks, dual-issue pairing, scalar folding), so two kernels
// computing the same expression on the same values can return NaNs of different payloads. Every finite and infinite
// result is the same in either order (IEEE add and multiply are commutative); only the payload of a NaN that meets
// another NaN can differ.
//
// These forms keep src0 = a, src1 = b on AMD (the same instruction the compiler emits, without the commute), so every
// kernel that computes an expression through them returns the same bits, NaN payloads included. Elsewhere they are the
// round-to-nearest intrinsics (the CUDA results of both operations are the canonical NaN, independent of the order) or,
// on the host, the plain operators.

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_ORDERED_FP_HD __host__ __device__ __forceinline__
#else
#define STRIX_ORDERED_FP_HD inline
#endif

namespace strix::core::ordered_fp {

STRIX_ORDERED_FP_HD float add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    float r;
    asm("v_add_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
#elif defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

STRIX_ORDERED_FP_HD float mul(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    float r;
    asm("v_mul_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
#elif defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

}  // namespace strix::core::ordered_fp
