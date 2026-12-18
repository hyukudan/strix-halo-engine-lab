// No-model probe: does an INT8 WMMA operand class pay for EXL3 (mul1 trellis) prefill GEMMs on this device?
//
// Arm F16: the production folded FP16 core (moe_core/grouped_f16.hpp, MT 8, CP 2, K64 folds): the GLM FAST prefill
//          body; trellis tiles decoded per 128 rows inside the kernel, v_wmma_f32_16x16x16_f16.
// Arm IU8: the same CTA (8 waves x 128 outputs x 128 rows, K64 stages, the same trellis reader) with the best case of
//          an integer class: weights decoded to unsigned bytes u = bytesum >> 2 (the mul1 value is affine in the
//          10-bit byte sum, so one global weight scale and no per-block scale), activations pre-quantised to signed
//          bytes with one scale per row, one I32 WMMA chain over the whole K (no per-group flush, no fold), one
//          cvt + fma per output in the epilogue (the weight offset is a rank-1 term on the row's code sum).
//          v_wmma_i32_16x16x16_iu8. The row quantiser is a separate launch and is timed with the arm.
// The probe is the device receipt of the operand-class question; it binds no engine. The IU8 body lives here and not
// in the shared core because it is not a qualified kernel family (see docs/engine/prefill/exl3-integer-operands.md).
//
//   strix-hip-exl3-iu8-probe [--rows 4096] [--in 4096] [--out 4096] [--bits 4] [--mats 4] [--repeats 5]
// Prints per arm: us per GEMM, TOPS (2 ops per multiply-accumulate, the FP16 FLOP convention), the relative RMS
// difference of the IU8 arm against the F16 arm, and the ratio. Matrices are distinct and cycled (--mats) so a
// repeated tensor does not sit in the last-level cache. Register-only class rates: hip_dense_iu4_probe `rates`.
#include "moe_core/exl3_trellis.hpp"
#include "moe_core/grouped_f16.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
namespace mc = strix::moe_core;
namespace ff = strix::moe_core::folded_f16;

#define CK(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("HIP %s at %d\n", hipGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

struct Mat {
    const std::uint32_t* trellis;
    const std::uint16_t* svh;
    unsigned input, output;
};
// The engine traits of the folded core, bound to the shared EXL3 device primitives.
struct Dec {
    template<int Bits> using LaneGeom = mc::LaneGeom<Bits>;
    template<int Bits> using TileStates = mc::TileStates<Bits>;
    template<class T> static __device__ __forceinline__ const T* uniform(const T* p) { return mc::uniform(p); }
    static __device__ __forceinline__ unsigned uni(unsigned v) { return static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(v))); }
    template<class... A> static __device__ __forceinline__ auto load_u32(A&&... a) { return mc::load_u32(static_cast<A&&>(a)...); }
    template<class... A> static __device__ __forceinline__ auto mul1_pair(A&&... a) { return mc::mul1_pair(static_cast<A&&>(a)...); }
    template<class... A> static __device__ __forceinline__ void hadamard128(A&&... a) { mc::hadamard128(static_cast<A&&>(a)...); }
};
struct Rows16 {
    const _Float16* x;
    float* y;
    unsigned row0, in, out;
    __device__ __forceinline__ const _Float16* input(unsigned r) const { return x + std::size_t{row0 + r} * in; }
    __device__ __forceinline__ float* output(unsigned r) const { return y + std::size_t{row0 + r} * out; }
};
struct Store {
    template<class Rows, class M>
    __device__ __forceinline__ void operator()(Rows rows, M m, unsigned r, unsigned col0, float (&v)[4], unsigned lane) const {
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            const unsigned o = col0 + lane + 32U * j;
            rows.output(r)[o] = v[j] * mc::half_bits(m.svh[o]);
        }
    }
};
struct Staged {
    static constexpr bool kFused = false;
    __device__ Staged offset(unsigned) const { return {}; }
};

template<int Bits> __global__ __launch_bounds__(256) void f16_kernel(Mat m, const _Float16* x, float* y) {
    __shared__ ff::StorageR<128> lds;
    ff::core<Bits, 8, 2, Dec, ff::FoldK64>(m, Rows16{x, y, blockIdx.y * 128U, m.input, m.output}, 128U, lds, Store{}, Staged{});
}

// ---- IU8 arm --------------------------------------------------------------------------------------------------------
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));
using U4 = std::uint32_t __attribute__((ext_vector_type(4)));

// LDS: 128 weight rows (lane = output, 64 k bytes) and 128 activation rows, pitch 20 dwords so b128 reads stay
// aligned and rows rotate banks; the epilogue reuses the block as I32 totals [64][128].
union alignas(16) Storage8 {
    struct { std::uint32_t w[128][20], a[128][20]; } stage;
    std::int32_t total[64][128];
};
static_assert(sizeof(Storage8) == 32768);

// Two mul1 states -> two unsigned bytes u = bytesum >> 2 (0 .. 255), first state in the low byte.
template<class S> __device__ __forceinline__ std::uint16_t pair_u8(S first, S second) {
    const std::uint32_t a = mc::hash16<0x83dcd12dU>(first.raw), b = mc::hash16<0x83dcd12dU>(second.raw);
    std::uint32_t low, both;
    asm("v_sad_u8 %0, %1, 0, 0" : "=v"(low) : "v"(a));
    asm("v_sad_hi_u8 %0, %1, 0, %2" : "=v"(both) : "v"(b), "v"(low));
    // both = (sum_b << 16) | sum_a, sums <= 1020: (both >> 2) keeps sum_a >> 2 in bits 0..7 and sum_b >> 2 in 16..23.
    const std::uint32_t q = both >> 2U;
    return static_cast<std::uint16_t>((q & 255U) | ((q >> 8U) & 0xff00U));
}

struct Rows8 {
    const std::uint8_t* a8;   // [rows][in] signed bytes
    const float* s1;          // per row: activation scale * 4 * kScale
    const float* s2;          // per row: activation scale * (kScale * 1025.5 + kBias) * sum of the row's codes
    float* y;
    unsigned row0, in, out;
};

template<int Bits> __global__ __launch_bounds__(256) void iu8_kernel(Mat m, Rows8 rows) {
    __shared__ Storage8 lds;
    const unsigned tid = threadIdx.x, lane = tid & 31U, wave = tid / 32U, c = lane & 15U;
    const unsigned col0 = blockIdx.x * 128U, row0 = blockIdx.y * 128U;
    const unsigned units = m.input / 16U;
    const mc::LaneGeom<Bits> geo(lane);
    const auto* packed = reinterpret_cast<const unsigned char*>(mc::uniform(m.trellis));
    // Activation chunks of a stage: 128 rows x 64 bytes = 512 chunks of 16 bytes, two per thread.
    const std::uint8_t* src[2];
    unsigned qrow[2], qcol[2];
#pragma unroll
    for (unsigned j = 0; j < 2U; ++j) {
        const unsigned q = tid + j * 256U;
        qrow[j] = q / 4U;
        qcol[j] = q % 4U;
        src[j] = rows.a8 + std::size_t{row0 + qrow[j]} * rows.in;
    }
    std::uint32_t raw[4][3];
    U4 xa[2];
    const auto fetch = [&](unsigned base) {
#pragma unroll
        for (unsigned kk = 0; kk < 4U; ++kk) {
            const auto* tile = packed + (std::size_t{base + kk} * (m.output / 16U) + col0 / 16U + wave) * Bits * 32U;
            raw[kk][0] = mc::load_u32(tile, geo.oa);
            raw[kk][1] = mc::load_u32(tile, geo.ob);
            raw[kk][2] = mc::load_u32(tile, geo.oc);
        }
#pragma unroll
        for (unsigned j = 0; j < 2U; ++j) xa[j] = *reinterpret_cast<const U4*>(src[j] + base * 16U + qcol[j] * 16U);
    };
    const unsigned ot = 2U * (wave & 3U), rt = 4U * (wave >> 2U);
    I8 acc[8] = {};
    fetch(0);
    for (unsigned base = 0; base < units; base += 4U) {
#pragma unroll
        for (unsigned kk = 0; kk < 4U; ++kk) {
            mc::TileStates<Bits> st;
            st.high = __builtin_amdgcn_alignbit(raw[kk][0], raw[kk][1], geo.align);
            st.low = __builtin_amdgcn_alignbit(raw[kk][1], raw[kk][2], geo.align);
            st.tail = raw[kk][2] << (32U - geo.align);
            const unsigned o = wave * 16U + lane / 4U, p = kk * 16U + (lane & 3U) * 2U;
            auto* w0 = reinterpret_cast<std::uint16_t*>(reinterpret_cast<std::uint8_t*>(lds.stage.w[o]) + p);
            auto* w1 = reinterpret_cast<std::uint16_t*>(reinterpret_cast<std::uint8_t*>(lds.stage.w[o + 8U]) + p);
            w0[0] = pair_u8(st.template state<0>(), st.template state<1>());
            w0[4] = pair_u8(st.template state<2>(), st.template state<3>());
            w1[0] = pair_u8(st.template state<4>(), st.template state<5>());
            w1[4] = pair_u8(st.template state<6>(), st.template state<7>());
        }
#pragma unroll
        for (unsigned j = 0; j < 2U; ++j) *reinterpret_cast<U4*>(&lds.stage.a[qrow[j]][qcol[j] * 4U]) = xa[j];
        __syncthreads();
        if (base + 4U < units) fetch(base + 4U);
        asm volatile("" ::: "memory");
#pragma unroll
        for (unsigned kk = 0; kk < 4U; ++kk) {
            const I4 b0 = *reinterpret_cast<const I4*>(&lds.stage.w[ot * 16U + c][kk * 4U]);
            const I4 b1 = *reinterpret_cast<const I4*>(&lds.stage.w[(ot + 1U) * 16U + c][kk * 4U]);
#pragma unroll
            for (unsigned t = 0; t < 4U; ++t) {
                const I4 a = *reinterpret_cast<const I4*>(&lds.stage.a[(rt + t) * 16U + c][kk * 4U]);
                acc[t] = STRIX_HIP_WMMA_IU8(true, a, false, b0, acc[t], false);
                acc[4U + t] = STRIX_HIP_WMMA_IU8(true, a, false, b1, acc[4U + t], false);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned h = 0; h < 2U; ++h) {
        if ((wave >> 2U) == h) {
#pragma unroll
            for (unsigned s = 0; s < 2U; ++s)
#pragma unroll
                for (unsigned t = 0; t < 4U; ++t)
#pragma unroll
                    for (unsigned j = 0; j < 8U; ++j)
                        lds.total[t * 16U + 2U * j + lane / 16U][(2U * (wave & 3U) + s) * 16U + c] = acc[4U * s + t][j];
        }
        __syncthreads();
        for (unsigned r = h * 64U + wave; r < (h + 1U) * 64U; r += 8U) {
            const float s1 = rows.s1[row0 + r], s2 = rows.s2[row0 + r];
            float v[4];
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) v[j] = static_cast<float>(lds.total[r - h * 64U][lane + 32U * j]) * s1 + s2;
            mc::hadamard128(v, lane);
#pragma unroll
            for (unsigned j = 0; j < 4U; ++j) {
                const unsigned o = col0 + lane + 32U * j;
                rows.y[std::size_t{row0 + r} * rows.out + o] = v[j] * mc::half_bits(m.svh[o]);
            }
        }
        __syncthreads();
    }
}

// Row quantiser: one CTA per row; code = RN(x / scale), scale = max|x| / 127; writes the two epilogue terms.
__global__ __launch_bounds__(256) void quant_kernel(const _Float16* x, std::uint8_t* a8, float* s1, float* s2, unsigned in) {
    __shared__ float red[256];
    __shared__ int sums[256];
    const unsigned tid = threadIdx.x;
    const _Float16* row = x + std::size_t{blockIdx.x} * in;
    float peak = 0.0F;
    for (unsigned k = tid; k < in; k += 256U) peak = fmaxf(peak, fabsf(static_cast<float>(row[k])));
    red[tid] = peak;
    __syncthreads();
    for (unsigned s = 128U; s > 0U; s >>= 1U) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    const float top = red[0], inv = top > 0.0F ? 127.0F / top : 0.0F;
    int sum = 0;
    for (unsigned k = tid; k < in; k += 256U) {
        const int code = static_cast<int>(rintf(static_cast<float>(row[k]) * inv));
        a8[std::size_t{blockIdx.x} * in + k] = static_cast<std::uint8_t>(code);
        sum += code;
    }
    sums[tid] = sum;
    __syncthreads();
    for (unsigned s = 128U; s > 0U; s >>= 1U) {
        if (tid < s) sums[tid] += sums[tid + s];
        __syncthreads();
    }
    if (tid == 0U) {
        const float scale = top / 127.0F;
        const float ks = mc::half_bits(0x1eeeU), kb = mc::half_bits(0xc931U);
        s1[blockIdx.x] = scale * 4.0F * ks;
        s2[blockIdx.x] = scale * (ks * 1025.5F + kb) * static_cast<float>(sums[0]);
    }
}

template<class F> double time_us(F&& launch, int reps) {
    launch(0);
    CK(hipDeviceSynchronize());
    hipEvent_t a, b;
    CK(hipEventCreate(&a));
    CK(hipEventCreate(&b));
    CK(hipEventRecord(a, nullptr));
    for (int i = 0; i < reps; ++i) launch(i);
    CK(hipEventRecord(b, nullptr));
    CK(hipEventSynchronize(b));
    float ms = 0;
    CK(hipEventElapsedTime(&ms, a, b));
    CK(hipEventDestroy(a));
    CK(hipEventDestroy(b));
    return 1000.0 * static_cast<double>(ms) / reps;
}

template<int Bits> int run(unsigned rows, unsigned in, unsigned out, unsigned mats, int repeats) {
    const std::size_t words = std::size_t{in / 16U} * (out / 16U) * static_cast<std::size_t>(Bits) * 8U;
    std::mt19937_64 rng(20261214ULL);
    std::vector<std::uint32_t> host_w(words * mats);
    for (auto& v : host_w) v = static_cast<std::uint32_t>(rng());
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<_Float16> host_x(std::size_t{rows} * in);
    for (auto& v : host_x) v = static_cast<_Float16>(normal(rng));
    std::vector<std::uint16_t> host_svh(out, 0x3c00U);  // 1.0
    std::uint32_t* w = nullptr;
    _Float16* x = nullptr;
    std::uint16_t* svh = nullptr;
    std::uint8_t* a8 = nullptr;
    float *s1 = nullptr, *s2 = nullptr, *y16 = nullptr, *y8 = nullptr;
    const std::size_t ybytes = std::size_t{rows} * out * sizeof(float);
    CK(hipMalloc(&w, host_w.size() * 4U));
    CK(hipMalloc(&x, host_x.size() * 2U));
    CK(hipMalloc(&svh, out * 2U));
    CK(hipMalloc(&a8, host_x.size()));
    CK(hipMalloc(&s1, rows * sizeof(float)));
    CK(hipMalloc(&s2, rows * sizeof(float)));
    CK(hipMalloc(&y16, ybytes));
    CK(hipMalloc(&y8, ybytes));
    CK(hipMemcpy(w, host_w.data(), host_w.size() * 4U, hipMemcpyHostToDevice));
    CK(hipMemcpy(x, host_x.data(), host_x.size() * 2U, hipMemcpyHostToDevice));
    CK(hipMemcpy(svh, host_svh.data(), out * 2U, hipMemcpyHostToDevice));
    const dim3 grid(out / 128U, rows / 128U), block(256);
    const auto mat = [&](int i) { return Mat{w + words * (static_cast<unsigned>(i) % mats), svh, in, out}; };
    const double t16 = time_us([&](int i) { hipLaunchKernelGGL(f16_kernel<Bits>, grid, block, 0, nullptr, mat(i), x, y16); }, repeats);
    const double tq = time_us([&](int) { hipLaunchKernelGGL(quant_kernel, dim3(rows), block, 0, nullptr, x, a8, s1, s2, in); }, repeats);
    const double t8 = time_us([&](int i) { hipLaunchKernelGGL(iu8_kernel<Bits>, grid, block, 0, nullptr, mat(i), Rows8{a8, s1, s2, y8, 0U, in, out}); }, repeats);
    // Same matrix in both arms for the numerical comparison.
    hipLaunchKernelGGL(f16_kernel<Bits>, grid, block, 0, nullptr, mat(0), x, y16);
    hipLaunchKernelGGL(iu8_kernel<Bits>, grid, block, 0, nullptr, mat(0), Rows8{a8, s1, s2, y8, 0U, in, out});
    CK(hipDeviceSynchronize());
    std::vector<float> h16(std::size_t{rows} * out), h8(h16.size());
    CK(hipMemcpy(h16.data(), y16, ybytes, hipMemcpyDeviceToHost));
    CK(hipMemcpy(h8.data(), y8, ybytes, hipMemcpyDeviceToHost));
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < h16.size(); ++i) {
        const double d = static_cast<double>(h8[i]) - static_cast<double>(h16[i]);
        num += d * d;
        den += static_cast<double>(h16[i]) * static_cast<double>(h16[i]);
    }
    const double ops = 2.0 * rows * static_cast<double>(in) * out;
    std::printf("exl3-iu8-probe rows %u in %u out %u bits %d mats %u\n", rows, in, out, Bits, mats);
    std::printf("  f16  gemm %9.1f us  %6.2f TOPS\n", t16, ops / t16 / 1e6);
    std::printf("  iu8  gemm %9.1f us  %6.2f TOPS  quant %8.1f us\n", t8, ops / t8 / 1e6, tq);
    std::printf("  ratio f16 / (iu8 + quant) %.3f   rel rms iu8 vs f16 %.3e\n", t16 / (t8 + tq), den > 0.0 ? std::sqrt(num / den) : 0.0);
    CK(hipFree(w)); CK(hipFree(x)); CK(hipFree(svh)); CK(hipFree(a8));
    CK(hipFree(s1)); CK(hipFree(s2)); CK(hipFree(y16)); CK(hipFree(y8));
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    unsigned rows = 4096, in = 4096, out = 4096, mats = 4;
    int bits = 4, repeats = 5;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const long value = std::strtol(argv[i + 1], nullptr, 10);
        if (value <= 0) { std::printf("bad value for %s\n", key.c_str()); return 2; }
        if (key == "--rows") rows = static_cast<unsigned>(value);
        else if (key == "--in") in = static_cast<unsigned>(value);
        else if (key == "--out") out = static_cast<unsigned>(value);
        else if (key == "--mats") mats = static_cast<unsigned>(value);
        else if (key == "--bits") bits = static_cast<int>(value);
        else if (key == "--repeats") repeats = static_cast<int>(value);
        else { std::printf("unknown option %s\n", key.c_str()); return 2; }
    }
    if (rows % 128U || in % 64U || out % 128U) { std::printf("rows and out multiples of 128, in a multiple of 64\n"); return 2; }
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) { std::printf("no HIP device\n"); return 77; }
    switch (bits) {
        case 3: return run<3>(rows, in, out, mats, repeats);
        case 4: return run<4>(rows, in, out, mats, repeats);
        case 5: return run<5>(rows, in, out, mats, repeats);
        case 6: return run<6>(rows, in, out, mats, repeats);
        default: std::printf("bits 3, 4, 5 or 6\n"); return 2;
    }
}
