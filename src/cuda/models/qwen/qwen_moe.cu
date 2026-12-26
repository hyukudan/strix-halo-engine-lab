// Exactness comments below describe the default FP32 route target. The explicit
// BF16 route-storage candidate is a separate, unqualified numerical target.
// CUDA routed-MoE prefill of the Qwen A8 profile, bit-identical to the HIP iu8 WMMA path (see include/strix/cuda/qwen_moe.hpp).
//
// Exactness notes (HIP sources at engine commit bf60d9d2; ISA = the gfx1151 disassembly):
// - The routed-MoE HIP TUs are built with -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee
//   and #pragma clang fp contract(off) (hip_moe_q4k_a8_known_rows.hip:14, hip_moe_q4k_a8_probe.hip:12). ISA check of
//   project_quantized_prefill_wmma<{0,1},16> (hip_moe_q4k_a8_known_rows.s:193768 / :188834): its 10 v_fma_f32 + 6 v_fmac_f32 +
//   1 v_dual_fmac_f32 are exactly the expf sequence (1 fma + 1 fmac) and three correctly rounded divisions
//   (v_div_scale/v_rcp/3x v_fma/2x v_fmac/v_div_fmas/v_div_fixup): g/(1+e), x/127, hv/delta. The chain epilogue is v_mul/
//   v_sub/v_add only. down_prefill_wmma<{1,0},16> (:197936 / :200810) has no FMA at all; float(r) is v_add_f32 0xcb400000
//   (x + -1.5*2^23, the same value as the source subtraction). prefill_prologue<1> (hip_moe_q4k_a8_probe.s:7306): 6 v_fma +
//   4 v_fmac = two correctly rounded divisions, v_rndne for rintf, v_maxmin for the clamp.
// - The merge is inline asm v_fmac_f32 current, w[slot], dot[slot] in slot order from current = 0
//   (hip_moe_experts_launcher.s:3152 + 215..470): __fmaf_rn(w, dot, current).
// - The expf of the SwiGLU (hip_moe_q4k_a8_known_rows.s:193768+3836..3857) multiplies g by -log2e (0xbfb8aa3b), fma with
//   -log2e, fmac with -log2e_lo (0xb2a5705f), rndne, v_exp, ldexp, then the two range selects on g with the thresholds
//   negated: the same operations as amd_expf(-g) (negation is exact).
// - Integer dots (iu8 WMMA in HIP, mma.sync s8 here) are exact: |dot| <= 32*127*31 < 2^22, accumulated from the magic seed
//   0x4b400000 so that int_as_float(acc) - 1.5*2^23 is float(dot) exactly (group_float, known_rows.hip:730).
// - Gate/up per group: HIP i = float(sc)*float(r), u = d*i, j = float(mn)*s, v = dm*j (known_rows.hip:833-836). Here
//   u = (d*sc)*float(r) and v = (dm*mn)*s with d*sc and dm*mn precomputed: d is FP16 (11-bit significand) and sc, mn < 64,
//   so d*sc and dm*mn are exact in FP32, and sc*r (< 2^23), mn*s (< 2^18) are exact too: both sides are the exact product
//   d*sc*r rounded once (same for zero signs, infinities and NaN). Every other operation is HIP's, in HIP's order.
#include "strix/env_flags.hpp"
#include "qwen_turbo_mode.hpp"
#include "../../core/moe_commit.cuh"
#include "strix/deferred_moe_status.hpp"
#include "../../core/moe_turbo_i8.cuh"
#include "strix/cuda/core/decode_rows.hpp"
#include "strix/cuda/qwen_moe.hpp"
#include "../../weight/ggml_sources.cuh"
#include "strix/cuda/qwen_route_bf16.hpp"
#include "moe_core/expert_gemm_select.hpp"
// Shared expert GEMM table (moe_core/expert_gemm_select.hpp): the Qwen4 CUDA MoE expert storage has no table row on any backend
// or regime (no block-scaled body for it), so every launch keeps the incumbent kernels of this file.
static_assert(!::strix::moe_core::expert_gemm::has_body(::strix::moe_core::expert_gemm::ExpertWeights::gguf_kquant,
                  ::strix::lowprec::capabilities(::strix::lowprec::Device::sm_120)),
              "Qwen4 CUDA MoE: a shared expert GEMM body now exists for gguf_kquant; bind it here (expert_tile_plan + launch_small_m)");
static_assert(!::strix::moe_core::expert_gemm::has_body(::strix::moe_core::expert_gemm::ExpertWeights::gguf_iq,
                  ::strix::lowprec::capabilities(::strix::lowprec::Device::sm_120)),
              "Qwen4 CUDA MoE: a shared expert GEMM body now exists for gguf_iq; bind it here (expert_tile_plan + launch_small_m)");

#include <cuda_fp16.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix::cuda::qwen_moe {
namespace {
using namespace ::strix::cuda::core::moe_a8;

// Storage primitives only; the HIP DA16 arithmetic/certificate is not imported.
// CUDA spelling of the HIP width-limited xor shuffle used by the shared include (integer max: bit-neutral).
__device__ __forceinline__ unsigned qwen_moe_shfl_xor(unsigned v,int delta,int width) {
    return __shfl_xor_sync(0xffffffffU,v,delta,width);
}
#define __shfl_xor qwen_moe_shfl_xor
#include "../../../hip_moe_route_bf16.inc"
#undef __shfl_xor

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// ---------------------------------------------------------------------------------------------------------------------
#include "../../core/moe_prefill_csr_body.inc"

// ---------------------------------------------------------------------------------------------------------------------
// project: project_quantized_prefill_wmma<Q5K,16> (known_rows.hip:860-909) for a tile of <= 64 assignments of one expert and 64
// outputs of both gate and up. 16 warps: warp w covers rows 16*(w%4).. and outputs 16*(w/4).. of both matrices
// (2 n8 tiles each). Per (row, output) element and matrix, four chains acc[p] (p = pair of groups 2p, 2p+1 of a K block),
// K blocks ascending, per pair (gate_up_chains :831-840):
//   u0 = (d*sc0)*float(r0), v0 = (dm*mn0)*s0, t0 = u0 - v0; u1, v1, t1 likewise; c0 = e0*t0, c1 = e1*t1;
//   pair = c0 + c1; acc[p] = acc[p] + pair;      fold (Chains::fold :782-785): (acc0 + acc1) + (acc2 + acc3).
// Pipeline: cp.async of K block b+1 (codes, raw weight blocks, deltas/sums) while block b computes.

// Serial down_activation_quantize of a tile's g/u values (Gt, Ut: [tile_rows][OUTS] FP32): shared by the exact and the moe_mma
// project kernels. NativeMath=false preserves exact gfx1151 bit-identity; NativeMath=true uses native CUDA SFU math in FAST/TURBO.
template <unsigned OUTS, unsigned THREADS, bool NativeMath = false>
__device__ __forceinline__ void project_activation_tile(const float* Gt, const float* Ut, const Rows& v, const amdmath::Tables& tables,
                                                        const unsigned* row_of, const unsigned* slot_of, unsigned count, unsigned out0) {
    const Csr& csr = v.csr;
    const unsigned lane = threadIdx.x & 31U, warp = threadIdx.x >> 5;
    // Serial down_activation_quantize per (assignment, 32-output group), one warp per job (known_rows.hip:888-909).
    const bool write_intermediates = v.intermediates.base != nullptr;
    for (unsigned job = warp; job < count * (OUTS / 32U); job += THREADS / 32U) {
        const unsigned a = job / (OUTS / 32U), quad = job % (OUTS / 32U), r = row_of[a], slot = slot_of[a];
        const unsigned feature = out0 + 32U * quad + lane, at_slot = slot * 2U * ffn + feature;
        const float gv = Gt[a * OUTS + 32U * quad + lane], uv = Ut[a * OUTS + 32U * quad + lane];
        float hv;
        if constexpr (NativeMath) {
            const float ex = __expf(-gv);
            hv = __fmul_rn(__fdividef(gv, __fadd_rn(1.0F, ex)), uv);
        } else {
            const float ex = amdmath::amd_expf(tables, -gv);
            hv = __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0F, ex)), uv);
        }
        float* output = write_intermediates ? at(v.intermediates, r) : nullptr;
        if (output) output[at_slot + ffn] = canon(uv);
        const unsigned bad = __ballot_sync(0xffffffffU, !finite(gv) || !finite(uv) || !finite(hv));
        if (bad != 0U) {
            if (output) output[at_slot] = canon(gv);
            if (lane == 0) { atomicOr(at(v.status, r), projection_nonfinite); atomicOr(csr.summary, projection_nonfinite); }
            continue;
        }
        float x = fabsf(hv);
        for (int s = 16; s != 0; s /= 2) x = fmaxf(x, __shfl_xor_sync(0xffffffffU, x, s));
        const bool tiny = x > 0.0F && x < 0x1p-119F;
        float delta, rounded;
        if constexpr (NativeMath) {
            delta = x == 0.0F || tiny ? 1.0F : __fmul_rn(x, 1.0F / 127.0F);
            const float inv_delta = x == 0.0F || tiny ? 1.0F : __fdividef(1.0F, delta);
            rounded = tiny ? 0.0F : rintf(__fmul_rn(hv, inv_delta));
        } else {
            delta = x == 0.0F || tiny ? 1.0F : __fdiv_rn(x, 127.0F);
            rounded = tiny ? 0.0F : rintf(__fdiv_rn(hv, delta));
        }
        const int code = static_cast<int>(fminf(127.0F, fmaxf(-127.0F, rounded)));
        int sum = code;
        for (int s = 16; s != 0; s /= 2) sum += __shfl_xor_sync(0xffffffffU, sum, s);
        if (output) output[at_slot] = hv;
        at(v.down_codes, r)[slot * ffn + feature] = static_cast<std::int8_t>(code);
        if (lane == 0) { at(v.down_deltas, r)[slot * (ffn / 32U) + feature / 32U] = delta; at(v.down_sums, r)[slot * (ffn / 32U) + feature / 32U] = sum; }
    }
}


struct MoeBinding {
 using Rows=qwen_moe::Rows; using Csr=qwen_moe::Csr; using Tables=amdmath::Tables;
 static constexpr unsigned hidden=qwen_moe::hidden,ffn=qwen_moe::ffn,projection_nonfinite=qwen_moe::projection_nonfinite;
 static constexpr unsigned top_k=qwen_moe::top_k,experts=qwen_moe::experts,streams=qwen_exp::kShape.hc_streams;
 static constexpr auto error_domain=static_cast<std::uint32_t>(DeferredMoeDomain::q4k_a8);
 template<unsigned OUTS,unsigned THREADS>
 __device__ static void activation_tile(const float* g,const float* u,const Rows& v,const Tables& tables,
                                       const unsigned* rows,const unsigned* slots,unsigned count,unsigned out) {
     project_activation_tile<OUTS,THREADS,false>(g,u,v,tables,rows,slots,count,out);
 }
 template<bool BF> __device__ static void route_store(float* p,std::uint64_t index,float v) { moe_route_store<BF>(p,index,v); }
 __device__ static float native_activation(float g,float u) { return __fmul_rn(__fdividef(g, __fadd_rn(1.0F, __expf(-g))), u); }
};
struct NativeMoeBinding : MoeBinding {
 template<unsigned OUTS,unsigned THREADS>
 __device__ static void activation_tile(const float* g,const float* u,const Rows& v,const Tables& tables,
                                       const unsigned* rows,const unsigned* slots,unsigned count,unsigned out) {
     project_activation_tile<OUTS,THREADS,true>(g,u,v,tables,rows,slots,count,out);
 }
};
bool native_math_enabled() { static const bool on=strix::envcfg::flag("STRIX_QRTX_MOE_NATIVE_MATH",true); return on; }
using Q4Source=weight::OperandSource<weight::GgmlTag<12>,weight::SignedA8Tag,OperandArch,weight::CudaFourChainImma>;
using Q5Source=weight::OperandSource<weight::GgmlTag<13>,weight::SignedA8Tag,OperandArch,weight::CudaFourChainImma>;
using Q6Source=weight::OperandSource<weight::GgmlTag<14>,weight::SignedA8Tag,OperandArch,weight::CudaFourChainImma>;
using Q51Source=weight::OperandSource<weight::GgmlTag<7>,weight::SignedA8Tag,OperandArch,weight::CudaFourChainImma>;
using Q8Source=weight::OperandSource<weight::GgmlTag<8>,weight::SignedA8Tag,OperandArch,weight::CudaFourChainImma>;
bool decode_rows_enabled() { static const bool on=strix::envcfg::flag("STRIX_QRTX_DECODE_KERNELS",true); return on; }
template<class K> void set_smem(K kernel,unsigned bytes);

template<unsigned T> using GsqSource=weight::OperandSource<weight::GgmlTag<T>,weight::SignedA8Tag,OperandArch,weight::GsqIq3SA8Dot4Cuda>;
template<unsigned T> void launch_gsq_project(const Rows& v,unsigned rows,const Weights& w,const amdmath::Tables& tables,cudaStream_t stream) {
    using Source=GsqSource<T>;
    if(rows<=kRowsMax && decode_rows_enabled()) {
        project_rows_kernel<Source,MoeBinding><<<dim3(csr_sizes(rows).max_tiles,ffn/32),1024,0,stream>>>(w.gate,w.up,v,tables);
    } else {
        using L=ProjLayout<Source>;
        static_assert(L::total<=101376,"GSQ projection shared budget");
        static bool once=(set_smem(project_kernel<Source,MoeBinding>,L::total),true); (void)once;
        project_kernel<Source,MoeBinding><<<dim3(csr_sizes(rows).max_tiles,ffn/kProjOuts),kProjThreads,L::total,stream>>>(w.gate,w.up,v,tables);
    }
    check(cudaGetLastError(),"GSQ A8 gate/up");
}
template<unsigned T> void launch_gsq_down(const Rows& v,unsigned rows,const Weights& w,cudaStream_t stream) {
    using Source=GsqSource<T>;
    if(rows<=kRowsMax && decode_rows_enabled()) {
        down_rows_kernel<Source,MoeBinding><<<dim3(csr_sizes(rows).max_tiles,hidden/8),256,0,stream>>>(w.down,v);
    } else {
        using L=DownLayout<Source>;
        static bool once=(set_smem(down_kernel<Source,MoeBinding>,L::total),true); (void)once;
        down_kernel<Source,MoeBinding><<<dim3(csr_sizes(rows).max_tiles,hidden/kDownOuts),kDownThreads,L::total,stream>>>(w.down,v);
    }
    check(cudaGetLastError(),"GSQ A8 down");
}
void validate_expert_arithmetic(const Weights& w,bool moe_mma) {
    namespace h32 = ::strix::moe_core::h32;
    const bool rotated = w.gate_type == h32::gguf_type || w.down_type == h32::gguf_type;
    if (rotated || w.arithmetic == ExpertArithmetic::h32_iq4_nl) {
        if (w.gate_type != h32::gguf_type || w.down_type != h32::gguf_type ||
            w.arithmetic != ExpertArithmetic::h32_iq4_nl || moe_mma)
            throw std::invalid_argument("CUDA H32 IQ4_NL requires paired native gate/up/down experts");
        return;
    }
    if(w.arithmetic==ExpertArithmetic::incumbent) return;
    const std::string name(::strix::qwen_packs::expert_arithmetic_name(w.arithmetic));
    if(!gsq_types(w)) throw std::invalid_argument(name+": unsupported expert storage");
    if(moe_mma) throw std::invalid_argument(name+": single-chain moe_mma composition unqualified");
}
template <class K> void set_smem(K kernel, unsigned bytes) {
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)), "MoE smem attribute");
}
template <class Source, bool RouteBF16, unsigned MT, unsigned NW>
void run_down_fast(dim3 grid, const Rows& v, const Weights& w, cudaStream_t s) {
    using L = FastDownLayout<Source, MT, NW>;
    static bool once = (set_smem(down_fast_kernel<Source, MoeBinding, RouteBF16, MT, NW>, L::total), true); (void)once;
    down_fast_kernel<Source, MoeBinding, RouteBF16, MT, NW><<<grid, L::THREADS, L::total, s>>>(w.down, v);
}
template <class Source, bool RouteBF16>
void run_down_exact(dim3 grid, const Rows& v, const Weights& w, cudaStream_t s) {
    static bool once = (set_smem(down_kernel<Source, MoeBinding, RouteBF16>, DownLayout<Source>::total), true); (void)once;
    down_kernel<Source, MoeBinding, RouteBF16><<<grid, kDownThreads, DownLayout<Source>::total, s>>>(w.down, v);
}

}  // namespace

CsrSizes csr_sizes(std::uint32_t rows) {
    const std::uint32_t a = rows * top_k;
    const auto bound = [&](std::uint32_t cap) { const std::uint32_t x = experts + (a + cap - 1U) / cap; return x < a ? x : a; };
    return {a, bound(hip_batch), bound(tile_rows)};
}

void enqueue_prologue(const Rows& v, std::uint32_t rows, std::uint32_t clear_words, cudaStream_t s) {
    prologue_kernel<<<rows, 256, 0, s>>>(v, clear_words);
    check(cudaGetLastError(), "MoE prologue");
}
void enqueue_csr(const Rows& v, std::uint32_t rows, cudaStream_t s, std::uint32_t rows_per_tile) {
    if (rows * top_k > 65535U * 32U) throw std::invalid_argument("MoE CSR rows");
    if (rows_per_tile == tile_rows) csr_kernel<tile_rows><<<1, 1024, 0, s>>>(v, rows);
    else if (rows_per_tile == ::strix::cuda::core::native_mma::kWideRows)
        csr_kernel<::strix::cuda::core::native_mma::kWideRows><<<1, 1024, 0, s>>>(v, rows);
    else throw std::invalid_argument("MoE CSR tile rows");
    check(cudaGetLastError(), "MoE CSR");
}
void enqueue_project(const Rows& v, std::uint32_t rows, const Weights& w, const amdmath::Tables& tables, cudaStream_t s, bool moe_mma) {
    validate_expert_arithmetic(w,moe_mma);
    if (w.arithmetic == ExpertArithmetic::h32_iq4_nl)
        throw std::invalid_argument("CUDA H32 IQ4_NL requires the native grouped expert entry");
    if(w.arithmetic==ExpertArithmetic::gsq_a8_dot4) {
        switch(w.gate_type) {
        case 18: launch_gsq_project<18>(v,rows,w,tables,s); break;
        case 21: launch_gsq_project<21>(v,rows,w,tables,s); break;
        case 22: launch_gsq_project<22>(v,rows,w,tables,s); break;
        case 23: launch_gsq_project<23>(v,rows,w,tables,s); break;
        case 42: launch_gsq_project<42>(v,rows,w,tables,s); break;
        default: throw std::invalid_argument("GSQ A8 gate storage");
        }
        return;
    }

    // Decode-shaped rows: up to core::decode_rows_max() (9..16 rows: the tile loop below runs chunks of 8). Under the FAST
    // moe_mma form the cut stays at kRowsMax, so 9..16-row FAST launches keep the qualified tensor-core form.
    const bool use_native_math = (moe_mma || w.native_math) && native_math_enabled();
    if (rows <= (moe_mma ? kRowsMax : core::decode_rows_max()) && decode_rows_enabled()) {
        const dim3 grid(csr_sizes(rows).max_tiles, ffn / 32U);
        const auto launch_rows = [&]<class Binding>() {
            if (w.gate_type == type_q5_k) project_rows_kernel<Q5Source, Binding><<<grid, 1024, 0, s>>>(w.gate, w.up, v, tables);
            else if (w.gate_type == type_q4_k) project_rows_kernel<Q4Source, Binding><<<grid, 1024, 0, s>>>(w.gate, w.up, v, tables);
            else throw std::invalid_argument("MoE gate type");
        };
        if (use_native_math) launch_rows.template operator()<NativeMoeBinding>();
        else launch_rows.template operator()<MoeBinding>();
        check(cudaGetLastError(), "MoE gate/up rows");
        return;
    }
    if (moe_mma) {
        constexpr unsigned MT = MOE_FP_MT, NW = MOE_FP_NW;
        const dim3 grid(csr_sizes(rows).max_tiles, ffn / (16U * NW));
        const auto launch_fast = [&]<class Binding>() {
            if (w.gate_type == type_q5_k) {
                using L = FastProjLayout<Q5Source, MT, NW>;
                static bool once = (set_smem(project_fast_kernel<Q5Source, Binding, MT, NW>, L::total), true); (void)once;
                project_fast_kernel<Q5Source, Binding, MT, NW><<<grid, L::THREADS, L::total, s>>>(w.gate, w.up, v, tables);
            } else if (w.gate_type == type_q4_k) {
                using L = FastProjLayout<Q4Source, MT, NW>;
                static bool once = (set_smem(project_fast_kernel<Q4Source, Binding, MT, NW>, L::total), true); (void)once;
                project_fast_kernel<Q4Source, Binding, MT, NW><<<grid, L::THREADS, L::total, s>>>(w.gate, w.up, v, tables);
            } else throw std::invalid_argument("MoE gate type");
        };
        if (use_native_math) launch_fast.template operator()<NativeMoeBinding>();
        else launch_fast.template operator()<MoeBinding>();
        check(cudaGetLastError(), "MoE gate/up moe_mma");
        return;
    }
    const dim3 grid(csr_sizes(rows).max_tiles, ffn / kProjOuts);
    if (w.gate_type == type_q5_k) {
        static bool once = (set_smem(project_kernel<Q5Source, MoeBinding>, ProjLayout<Q5Source>::total), true); (void)once;
        project_kernel<Q5Source, MoeBinding><<<grid, kProjThreads, ProjLayout<Q5Source>::total, s>>>(w.gate, w.up, v, tables);
    } else if (w.gate_type == type_q4_k) {
        static bool once = (set_smem(project_kernel<Q4Source, MoeBinding>, ProjLayout<Q4Source>::total), true); (void)once;
        project_kernel<Q4Source, MoeBinding><<<grid, kProjThreads, ProjLayout<Q4Source>::total, s>>>(w.gate, w.up, v, tables);
    } else throw std::invalid_argument("MoE gate type");
    check(cudaGetLastError(), "MoE gate/up");
}
template <bool RouteBF16>
void enqueue_down_storage(const Rows& v, std::uint32_t rows, const Weights& w, cudaStream_t s, bool moe_mma) {
    validate_expert_arithmetic(w,moe_mma);
    if (w.arithmetic == ExpertArithmetic::h32_iq4_nl)
        throw std::invalid_argument("CUDA H32 IQ4_NL requires the native grouped expert entry");
    if(w.arithmetic==ExpertArithmetic::gsq_a8_dot4) {
        if(w.down_type==20) launch_gsq_down<20>(v,rows,w,s);
        else if(w.down_type==42) launch_gsq_down<42>(v,rows,w,s);
        else throw std::invalid_argument("GSQ A8 down storage");
        return;
    }

    // Decode-shaped rows: up to core::decode_rows_max() (9..16 rows: the tile loop below runs chunks of 8). Under the FAST
    // moe_mma form the cut stays at kRowsMax, so 9..16-row FAST launches keep the qualified tensor-core form.
    if (rows <= (moe_mma ? kRowsMax : core::decode_rows_max()) && decode_rows_enabled()) {
        const dim3 grid(csr_sizes(rows).max_tiles, hidden / 8U);
        if (w.down_type == type_q5_1) down_rows_kernel<Q51Source, MoeBinding, RouteBF16><<<grid, 256, 0, s>>>(w.down, v);
        else if (w.down_type == type_q8_0) down_rows_kernel<Q8Source, MoeBinding, RouteBF16><<<grid, 256, 0, s>>>(w.down, v);
        else if constexpr (ffn % 256U == 0U) {
            if (w.down_type == type_q4_k) down_rows_kernel<Q4Source, MoeBinding, RouteBF16><<<grid, 256, 0, s>>>(w.down, v);
            else if (w.down_type == type_q5_k) down_rows_kernel<Q5Source, MoeBinding, RouteBF16><<<grid, 256, 0, s>>>(w.down, v);
            else if (w.down_type == type_q6_k) down_rows_kernel<Q6Source, MoeBinding, RouteBF16><<<grid, 256, 0, s>>>(w.down, v);
            else throw std::invalid_argument("MoE down type");
        } else throw std::invalid_argument("MoE down type");
        check(cudaGetLastError(), "MoE down rows");
        return;
    }
    if (moe_mma) {
        constexpr unsigned MT = MOE_FD_MT, NW = MOE_FD_NW;
        const dim3 grid(csr_sizes(rows).max_tiles, hidden / (16U * NW));
        if (w.down_type == type_q5_1) run_down_fast<Q51Source, RouteBF16, MT, NW>(grid, v, w, s);
        else if (w.down_type == type_q8_0) run_down_fast<Q8Source, RouteBF16, MT, NW>(grid, v, w, s);
        else if constexpr (ffn % 256U == 0U) {
            if (w.down_type == type_q4_k) run_down_fast<Q4Source, RouteBF16, MT, NW>(grid, v, w, s);
            else if (w.down_type == type_q5_k) run_down_fast<Q5Source, RouteBF16, MT, NW>(grid, v, w, s);
            else if (w.down_type == type_q6_k) run_down_fast<Q6Source, RouteBF16, MT, NW>(grid, v, w, s);
            else throw std::invalid_argument("MoE down type");
        } else throw std::invalid_argument("MoE down type");
        check(cudaGetLastError(), "MoE down moe_mma");
        return;
    }
    const dim3 grid(csr_sizes(rows).max_tiles, hidden / kDownOuts);
    if (w.down_type == type_q5_1) run_down_exact<Q51Source, RouteBF16>(grid, v, w, s);
    else if (w.down_type == type_q8_0) run_down_exact<Q8Source, RouteBF16>(grid, v, w, s);
    else if constexpr (ffn % 256U == 0U) {
        if (w.down_type == type_q4_k) run_down_exact<Q4Source, RouteBF16>(grid, v, w, s);
        else if (w.down_type == type_q5_k) run_down_exact<Q5Source, RouteBF16>(grid, v, w, s);
        else if (w.down_type == type_q6_k) run_down_exact<Q6Source, RouteBF16>(grid, v, w, s);
        else throw std::invalid_argument("MoE down type");
    } else throw std::invalid_argument("MoE down type");
    check(cudaGetLastError(), "MoE down");
}
namespace {
using namespace ::strix::cuda::core::moe_a8;
void validate_route_storage(const Rows& v, std::uint32_t rows) {
    if (v.route_bf16) qwen_route::validate_view(reinterpret_cast<std::uintptr_t>(v.rawdots.base),
        v.rawdots.stride, v.rawdot_capacity, rows, true);
}
} // namespace

void enqueue_down(const Rows& v, std::uint32_t rows, const Weights& w, cudaStream_t s, bool moe_mma) {
    validate_route_storage(v, rows);
    if (v.route_bf16 && (native_types(w) || w.arithmetic==ExpertArithmetic::gsq_a8_dot4))
        qwen_route::require_composition(true, qwen_route::Composition::other_weight_pack);
    if (v.route_bf16) enqueue_down_storage<true>(v, rows, w, s, moe_mma);
    else enqueue_down_storage<false>(v, rows, w, s, moe_mma);
}
void enqueue_merge(const Rows& v, std::uint32_t rows, cudaStream_t s) {
    validate_route_storage(v, rows);
    check(launch_merge<MoeBinding>(v, rows, s), "MoE merge");
}
void enqueue_commit(const Rows& v, std::uint32_t rows, std::uint32_t* record, cudaStream_t s,
                    const moe_slot_merge::CommitInjection* injection) {
    check(launch_commit<MoeBinding>(v, rows, record, s, injection), "MoE commit");
}
bool gsq_types(const Weights& w) {
    const bool gate=w.gate_type==18 || w.gate_type==21 || w.gate_type==22 || w.gate_type==23 || w.gate_type==42;
    const bool down=w.down_type==20 || w.down_type==42;
    return gate && down;
}
bool native_types(const Weights& w) {
    if(w.arithmetic==ExpertArithmetic::gsq_a8_dot4 && gsq_types(w)) return false;

    const bool a8_gate = w.gate_type == type_q4_k || w.gate_type == type_q5_k;
    const bool kquant_down = (ffn % 256U == 0U) &&
        (w.down_type == type_q4_k || w.down_type == type_q5_k || w.down_type == type_q6_k);
    const bool a8_down = w.down_type == type_q5_1 || w.down_type == type_q8_0 || kquant_down;
    return !(a8_gate && a8_down);
}

// gsq-iq-bf16mma-cuda-v1 (FAST, explicit selection only): the GSQ storage type binds the tensor-core kernels at compile
// time. Same CSR tiles, input rows, intermediates and rawdots as the native route; merge / commit are unchanged.
namespace native_mma = ::strix::cuda::core::native_mma;
// Steps of native_mma::decode_form(rows) bind the decode-tile trait (one m16 block, deep weight ring); launches of
// native_mma::wide_form bind the wide trait (128-row CSR tiles, 512 threads, dynamic stage memory). All bitwise the same.
enum class MmaForm { tile, decode, wide };
template <class K> void stage_attribute(K kernel, unsigned bytes) {
    static_assert(native_mma::kWideThreads <= 1024U, "block size");
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)), "MoE wide stage attribute");
}
template <unsigned G> void launch_mma_project(const Rows& v, const Weights& w, unsigned tiles, MmaForm form, cudaStream_t s) {
    const dim3 grid(tiles, ffn / kMmaProjectOutputs);
    if (form == MmaForm::decode)
        native_mma_project_kernel<G, MoeBinding, native_mma::kDecodeMBlocks, native_mma::kDecodeAhead><<<grid, kMmaThreads, 0, s>>>(w.gate, w.up, v);
    else if (form == MmaForm::wide) {
        constexpr unsigned bytes = native_mma_stage_bytes(native_mma::kWideMBlocks, true);
        const auto kernel = native_mma_project_kernel<G, MoeBinding, native_mma::kWideMBlocks>;
        static const bool attribute = (stage_attribute(kernel, bytes), true);
        (void)attribute;
        kernel<<<grid, native_mma::kWideThreads, bytes, s>>>(w.gate, w.up, v);
    } else native_mma_project_kernel<G, MoeBinding><<<grid, kMmaThreads, 0, s>>>(w.gate, w.up, v);
}
template <unsigned T> void launch_mma_down(const Rows& v, const Weights& w, unsigned tiles, MmaForm form, cudaStream_t s) {
    const dim3 grid(tiles, hidden / kMmaDownOutputs);
    if (form == MmaForm::decode)
        native_mma_down_kernel<T, MoeBinding, native_mma::kDecodeMBlocks, native_mma::kDecodeAhead><<<grid, kMmaThreads, 0, s>>>(w.down, v);
    else if (form == MmaForm::wide) {
        constexpr unsigned bytes = native_mma_stage_bytes(native_mma::kWideMBlocks, false);
        const auto kernel = native_mma_down_kernel<T, MoeBinding, native_mma::kWideMBlocks>;
        static const bool attribute = (stage_attribute(kernel, bytes), true);
        (void)attribute;
        kernel<<<grid, native_mma::kWideThreads, bytes, s>>>(w.down, v);
    } else native_mma_down_kernel<T, MoeBinding><<<grid, kMmaThreads, 0, s>>>(w.down, v);
}
// The tensor-core form of a launch: decided on the host from the row count alone, before the CSR (its tile rows follow).
MmaForm mma_form(const Weights& w, std::uint32_t rows) {
    if (w.decode_tile && native_mma::decode_form(rows)) return MmaForm::decode;
    const unsigned min_avg = w.wide_min_avg ? w.wide_min_avg : native_mma::kWideMinAvgRows;
    if (w.wide_tile && native_mma::wide_form(std::uint64_t{rows} * top_k, experts, min_avg)) return MmaForm::wide;
    return MmaForm::tile;
}
void enqueue_mma_experts(const Rows& v, const Weights& w, unsigned tiles, MmaForm form, cudaStream_t s) {
    switch (w.gate_type) {
    case 18: launch_mma_project<18>(v, w, tiles, form, s); break;
    case 21: launch_mma_project<21>(v, w, tiles, form, s); break;
    case 22: launch_mma_project<22>(v, w, tiles, form, s); break;
    case 23: launch_mma_project<23>(v, w, tiles, form, s); break;
    case 42: launch_mma_project<42>(v, w, tiles, form, s); break;
    default: throw std::invalid_argument("gsq-iq-bf16mma-cuda-v1: gate storage");
    }
    check(cudaGetLastError(), "MoE tensor-core gate/up");
    if (w.down_type == 20) launch_mma_down<20>(v, w, tiles, form, s);
    else if (w.down_type == 42) launch_mma_down<42>(v, w, tiles, form, s);
    else throw std::invalid_argument("gsq-iq-bf16mma-cuda-v1: down storage");
    check(cudaGetLastError(), "MoE tensor-core down");
}

// gsq-iq-i8mma-turbo-cuda-v1 (TURBO, profile row expert_turbo or explicit selection): int8 IMMA over the shared A8 input
// codes (prologue) and the A8 down codes (project_activation_tile, run by the TURBO project kernel). Same CSR tiles;
// rawdots in the native layout, merge / commit unchanged. Grids keep (tiles, slices); the kernels map blocks tile-major
// (native_mma::tile_major). Steps of native_mma::decode_form(rows) bind the decode-tile trait (one m16 block, the shared
// kDecodeAhead-deep weight ring), exactly as the BF16 experts above: bitwise the int8 tile form, same lever (decode_tile).
template <unsigned G> void launch_turbo_project(const Rows& v, const Weights& w, const amdmath::Tables& tables, unsigned tiles,
                                                bool decode, cudaStream_t s) {
    namespace mt = core::moe_turbo;
    const dim3 grid(tiles, ffn / mt::kTurboProjectOutputs);
    const auto launch = [&]<class Binding>() {
        if (decode)
            mt::turbo_project_kernel<G, Binding, native_mma::kDecodeMBlocks, native_mma::kDecodeAhead>
                <<<grid, mt::kTurboThreads, 0, s>>>(w.gate, w.up, v, tables);
        else mt::turbo_project_kernel<G, Binding><<<grid, mt::kTurboThreads, 0, s>>>(w.gate, w.up, v, tables);
    };
    if (native_math_enabled()) launch.template operator()<NativeMoeBinding>();
    else launch.template operator()<MoeBinding>();
}
template <unsigned D> void launch_turbo_down(const Rows& v, const Weights& w, unsigned tiles, bool decode, cudaStream_t s) {
    namespace mt = core::moe_turbo;
    const dim3 grid(tiles, hidden / mt::kTurboDownOutputs);
    if (decode)
        mt::turbo_down_kernel<D, MoeBinding, native_mma::kDecodeMBlocks, native_mma::kDecodeAhead><<<grid, mt::kTurboThreads, 0, s>>>(w.down, v);
    else mt::turbo_down_kernel<D, MoeBinding><<<grid, mt::kTurboThreads, 0, s>>>(w.down, v);
}
void enqueue_turbo_experts(const Rows& v, std::uint32_t rows, const Weights& w, const amdmath::Tables& tables, unsigned tiles,
                           cudaStream_t s) {
    if (!v.codes.base || !v.deltas.base || !v.down_codes.base || !v.down_deltas.base)
        throw std::invalid_argument("gsq-iq-i8mma-turbo-cuda-v1 needs the A8 input and down code buffers");
    const bool decode = w.decode_tile && native_mma::decode_form(rows);
    switch (w.gate_type) {
    case 18: launch_turbo_project<18>(v, w, tables, tiles, decode, s); break;
    case 21: launch_turbo_project<21>(v, w, tables, tiles, decode, s); break;
    case 22: launch_turbo_project<22>(v, w, tables, tiles, decode, s); break;
    case 23: launch_turbo_project<23>(v, w, tables, tiles, decode, s); break;
    case 42: launch_turbo_project<42>(v, w, tables, tiles, decode, s); break;
    default: throw std::invalid_argument("gsq-iq-i8mma-turbo-cuda-v1: gate storage");
    }
    check(cudaGetLastError(), "MoE TURBO int8 gate/up");
    if (w.down_type == 20) launch_turbo_down<20>(v, w, tiles, decode, s);
    else if (w.down_type == 42) launch_turbo_down<42>(v, w, tiles, decode, s);
    else throw std::invalid_argument("gsq-iq-i8mma-turbo-cuda-v1: down storage");
    check(cudaGetLastError(), "MoE TURBO int8 down");
}

bool enqueue_routed(const Rows& v, std::uint32_t rows, const Weights& w, const amdmath::Tables& tables, cudaStream_t s,
                    bool moe_mma) {
    validate_expert_arithmetic(w,moe_mma);
    validate_route_storage(v, rows);
    if (v.route_bf16 && (native_types(w) || w.arithmetic==ExpertArithmetic::gsq_a8_dot4))
        qwen_route::require_composition(true, qwen_route::Composition::other_weight_pack);
    // The wide tensor-core form cuts the CSR tiles at 128 rows (every other route reads 64-row tiles).
    const bool wide_mma = native_types(w) && w.arithmetic == ExpertArithmetic::gsq_bf16_mma && mma_form(w, rows) == MmaForm::wide;
    enqueue_csr(v, rows, s, wide_mma ? native_mma::kWideRows : tile_rows);
    if (native_types(w)) {
        if (!v.intermediates.base) throw std::invalid_argument("MoE native expert types need Rows::intermediates");
        if (w.arithmetic != ExpertArithmetic::h32_iq4_nl &&
            (quant::geometry(w.gate_type).block_elements == 0 || quant::geometry(w.down_type).block_elements == 0))
            throw std::invalid_argument("MoE expert type without a decoder");
        const unsigned tiles = csr_sizes(rows).max_tiles;
        if (w.arithmetic == ExpertArithmetic::gsq_bf16_mma) {
            const MmaForm form = mma_form(w, rows);
            enqueue_mma_experts(v, w, form == MmaForm::wide ? native_mma::tile_bound(rows * top_k, experts, native_mma::kWideRows) : tiles,
                                form, s);
            return false;   // tensor-core GSQ experts: the moe_mma candidate form did not run
        }
        if (w.arithmetic == ExpertArithmetic::gsq_i8_turbo) {
            enqueue_turbo_experts(v, rows, w, tables, tiles, s);
            return false;   // TURBO integer GSQ experts: the moe_mma candidate form did not run
        }
        // The storage type binds the compile-time typed decoder (bitwise the runtime-type values; see with_native_source).
        weight::with_native_source<OperandArch>(w.gate_type, [&]<class Source>() {
            native_project_kernel<Source,MoeBinding><<<dim3(tiles, ffn / kNativeProjectOutputs), kNativeThreads, 0, s>>>(w.gate, w.up, w.gate_type, v);
        });
        check(cudaGetLastError(), "MoE native gate/up");
        weight::with_native_source<OperandArch>(w.down_type, [&]<class Source>() {
            native_down_kernel<Source,MoeBinding><<<dim3(tiles, hidden / kNativeDownOutputs), kNativeThreads, 0, s>>>(w.down, w.down_type, v);
        });
        check(cudaGetLastError(), "MoE native down");
        return false;   // native experts: candidate MMA arithmetic did not run
    }
    enqueue_project(v, rows, w, tables, s, moe_mma);
    enqueue_down(v, rows, w, s, moe_mma);
    // enqueue_project / enqueue_down_storage run the rows kernels for at most kRowsMax rows with the decode kernels on: no MMA ran.
    return moe_mma && !(rows <= kRowsMax && decode_rows_enabled());
}
void enqueue_combine(const Rows& v, std::uint32_t rows, std::uint32_t* record, cudaStream_t s) {
    enqueue_merge(v, rows, s);
    enqueue_commit(v, rows, record, s);
}

bool commit_injection_requested() { return commit_injection_enabled(); }

#if !defined(__HIPCC__)
namespace moe_mxfp8 {

constexpr bool kSupported = (experts == 256U);

bool enabled() {
    if constexpr (!kSupported) return false;
    static int env = -2;
    return qwen_turbo_mode::flag_or_turbo("STRIX_QRTX_MOE_MXFP8", env);
}

constexpr unsigned kBlock = 32U;
constexpr unsigned kBM = 128U;  // 2 x 64-row subtiles sharing every weight load (2x less weight traffic!)
constexpr unsigned kBMSub = 64U;
constexpr unsigned kBN = 128U;  // gate/up: 64 gate + 64 up; down: 128 hidden outputs
constexpr unsigned kBK = 128U;  // 4 x 32-elem MX blocks per stage
constexpr unsigned kBlocksPerStage = kBK / kBlock;
constexpr unsigned kStages = 2U;
constexpr unsigned kRowBytes = 144U;  // 128 codes + 4 ue8m0 + 12 pad (bank-conflict-free)
constexpr unsigned kScaleOffset = 128U;
constexpr unsigned kStageRows = kBN + kBM;  // 256
constexpr unsigned kStageBytes = kStageRows * kRowBytes;  // 36,864 B
constexpr unsigned kSmemBytes = kStages * kStageBytes;    // 73,728 B
constexpr unsigned kThreads = 256U;  // 8 warps = 4 row-warps (16 rows/subtile each) x 2 col-warps (64 outputs each)

static_assert(hidden % kBK == 0U && ffn % kBK == 0U && ffn % 64U == 0U && hidden % kBN == 0U);
static_assert(kSmemBytes <= 99U * 1024U);

__device__ __forceinline__ void red_add_f32(float* addr, float val) {
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(val));
}

__device__ __forceinline__ std::uint8_t e4m3_rn_satfinite(float v) {
    std::uint16_t bits;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(bits) : "f"(0.0F), "f"(v));
    return static_cast<std::uint8_t>(bits & 0xFFU);
}

__device__ __forceinline__ std::uint8_t ue8m0_from_amax(float amax) {
    if (!(amax > 0.0F)) return 0U;
    if (amax != amax) return 255U;
    const float q = amax * (1.0F / 448.0F);
    const unsigned bits = __float_as_uint(q);
    int e = static_cast<int>((bits >> 23U) & 0xFFU);
    if ((bits & 0x007FFFFFU) != 0U) ++e;
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    return static_cast<std::uint8_t>(e);
}

__device__ __forceinline__ float ue8m0_inv(std::uint8_t e) {
    if (e == 0U || e == 255U) return 1.0F;
    const int inv_e = 254 - static_cast<int>(e);
    if (inv_e <= 0) return 0.0F;
    return __uint_as_float(static_cast<unsigned>(inv_e) << 23U);
}

__device__ __forceinline__ void mma_mxfp8(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1,
                                          unsigned sa, unsigned sb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
                 ".f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#else
    (void)c; (void)a; (void)b0; (void)b1; (void)sa; (void)sb;
    __trap();
#endif
}

__device__ __forceinline__ void cp_async16_zfill(std::uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    const unsigned sz = pred ? 16U : 0U;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(sz));
}
__device__ __forceinline__ void cp_async4_zfill(std::uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    const unsigned sz = pred ? 4U : 0U;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void q4k_scale_min(int j, const std::uint8_t* q, std::uint8_t& d, std::uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63U;
        m = q[j + 4] & 63U;
    } else {
        d = (q[j + 4] & 0x0FU) | ((q[j - 4] >> 6U) << 4U);
        m = (q[j + 4] >> 4U) | ((q[j] >> 6U) << 4U);
    }
}

#include "../../core/moe_mxfp8_kernels_body.inc"

struct LayerWeightsMxfp8 {
    std::uint8_t* gate_codes = nullptr;
    std::uint8_t* gate_scales = nullptr;
    std::uint8_t* up_codes = nullptr;
    std::uint8_t* up_scales = nullptr;
    std::uint8_t* down_codes = nullptr;
    std::uint8_t* down_scales = nullptr;
};

struct Key {
    const std::uint8_t* g;
    const std::uint8_t* u;
    const std::uint8_t* d;
    bool operator==(const Key& o) const { return g == o.g && u == o.u && d == o.d; }
};
struct KeyHash {
    std::size_t operator()(const Key& k) const {
        const auto a = reinterpret_cast<std::uintptr_t>(k.g);
        const auto b = reinterpret_cast<std::uintptr_t>(k.u);
        const auto c = reinterpret_cast<std::uintptr_t>(k.d);
        return a ^ (b * 0x9e3779b97f4a7c15ULL) ^ (c * 0x517cc1b727220a95ULL);
    }
};

struct Cache {
    std::unordered_map<Key, LayerWeightsMxfp8, KeyHash> layers;
    std::uint8_t* act_codes = nullptr;
    std::uint8_t* act_scales = nullptr;
    std::uint8_t* down_codes = nullptr;
    std::uint8_t* down_scales = nullptr;
    unsigned* csr_counts = nullptr;
    unsigned* csr_offsets = nullptr;
    unsigned* csr_fail = nullptr;
    std::uint32_t act_cap = 0;
    bool disabled = false;

    void ensure_scratch(std::uint32_t rows) {
        if (!csr_counts) {
            check(cudaMalloc(&csr_counts, std::size_t{kCsrBlocks} * experts * sizeof(unsigned)), "mxfp8 csr_counts");
            check(cudaMalloc(&csr_offsets, std::size_t{kCsrBlocks} * experts * sizeof(unsigned)), "mxfp8 csr_offsets");
            check(cudaMalloc(&csr_fail, 2U * sizeof(unsigned)), "mxfp8 csr_fail");
            check(cudaMemset(csr_fail, 0, 2U * sizeof(unsigned)), "mxfp8 csr_fail zero");
        }
        if (rows <= act_cap) return;
        if (act_codes) cudaFree(act_codes);
        if (act_scales) cudaFree(act_scales);
        if (down_codes) cudaFree(down_codes);
        if (down_scales) cudaFree(down_scales);
        const std::size_t ac = static_cast<std::size_t>(rows) * hidden;
        const std::size_t as = static_cast<std::size_t>(rows) * (hidden / kBlock);
        const std::size_t dc = static_cast<std::size_t>(rows) * top_k * ffn;
        const std::size_t ds = static_cast<std::size_t>(rows) * top_k * (ffn / kBlock);
        check(cudaMalloc(&act_codes, ac), "mxfp8 act_codes");
        check(cudaMalloc(&act_scales, as), "mxfp8 act_scales");
        check(cudaMalloc(&down_codes, dc), "mxfp8 down_codes");
        check(cudaMalloc(&down_scales, ds), "mxfp8 down_scales");
        act_cap = rows;
    }

    const LayerWeightsMxfp8* get_or_build(const Weights& w, cudaStream_t s) {
        const Key key{w.gate, w.up, w.down};
        if (auto it = layers.find(key); it != layers.end()) return &it->second;
        if (disabled) return nullptr;
        constexpr std::uint64_t kGateElems = static_cast<std::uint64_t>(experts) * ffn * hidden;
        constexpr std::uint64_t kDownElems = static_cast<std::uint64_t>(experts) * hidden * ffn;
        constexpr std::size_t kNeedBytes = (2ULL * kGateElems + kDownElems) + (2ULL * kGateElems + kDownElems) / kBlock;
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < kNeedBytes + (2ULL << 30U)) {
            std::fprintf(stderr, "moe_mxfp8: VRAM cap reached after %zu layers (free=%.2f GiB total=%.2f GiB need=%.2f GiB)\n",
                         layers.size(), free_b / (1024.0 * 1024.0 * 1024.0), total_b / (1024.0 * 1024.0 * 1024.0),
                         kNeedBytes / (1024.0 * 1024.0 * 1024.0));
            disabled = true;
            return nullptr;
        }
        LayerWeightsMxfp8 lw;
        check(cudaMalloc(&lw.gate_codes, kGateElems), "mxfp8 gate_codes");
        check(cudaMalloc(&lw.gate_scales, kGateElems / kBlock), "mxfp8 gate_scales");
        check(cudaMalloc(&lw.up_codes, kGateElems), "mxfp8 up_codes");
        check(cudaMalloc(&lw.up_scales, kGateElems / kBlock), "mxfp8 up_scales");
        check(cudaMalloc(&lw.down_codes, kDownElems), "mxfp8 down_codes");
        check(cudaMalloc(&lw.down_scales, kDownElems / kBlock), "mxfp8 down_scales");
        const std::uint64_t g_blk = kGateElems / kBlock;
        const std::uint64_t d_blk = kDownElems / kBlock;
        transcode_q4k_kernel<<<static_cast<unsigned>((g_blk + 7U) / 8U), 256, 0, s>>>(w.gate, lw.gate_codes, lw.gate_scales, g_blk);
        transcode_q4k_kernel<<<static_cast<unsigned>((g_blk + 7U) / 8U), 256, 0, s>>>(w.up, lw.up_codes, lw.up_scales, g_blk);
        transcode_q51_kernel<<<static_cast<unsigned>((d_blk + 7U) / 8U), 256, 0, s>>>(w.down, lw.down_codes, lw.down_scales, d_blk);
        check(cudaGetLastError(), "mxfp8 transcode");
        auto [it, _] = layers.emplace(key, lw);
        return &it->second;
    }
};

Cache& cache() {
    thread_local Cache c;
    return c;
}

#include "../../core/moe_mxfp8_gemm_body.inc"

bool try_enqueue(const Rows& v, std::uint32_t rows, std::uint32_t clear_words, const Weights& w,
                 std::uint32_t* record, cudaStream_t s, const moe_slot_merge::CommitInjection* injection,
                 cudaEvent_t wait_before_commit) {
    if (!enabled() || rows < 256U) return false;
    static bool logged_skip = false;
    if (w.arithmetic != ExpertArithmetic::incumbent || w.gate_type != type_q4_k || w.down_type != type_q5_1) {
        if (!logged_skip) {
            std::fprintf(stderr, "moe_mxfp8: skip arith=%d gate_t=%u down_t=%u\n",
                         static_cast<int>(w.arithmetic), w.gate_type, w.down_type);
            logged_skip = true;
        }
        return false;
    }
    Cache& c = cache();
    const LayerWeightsMxfp8* lw = c.get_or_build(w, s);
    if (!lw) {
        if (!logged_skip) {
            std::fprintf(stderr, "moe_mxfp8: disabled (insufficient VRAM)\n");
            logged_skip = true;
        }
        return false;
    }
    static bool logged_ok = false;
    if (!logged_ok) {
        std::size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        std::fprintf(stderr, "moe_mxfp8: ACTIVE rows=%u (vram free=%.2f/%.2f GiB after %zu layers)\n",
                     rows, fb / (1024.0 * 1024.0 * 1024.0), tb / (1024.0 * 1024.0 * 1024.0), c.layers.size());
        logged_ok = true;
    }
    c.ensure_scratch(rows);
    static bool attr_done = false;
    if (!attr_done) {
        set_smem(gate_up_kernel, kSmemBytes);
        set_smem(down_kernel, kSmemBytes);
        attr_done = true;
    }
    static const bool prof = strix::envcfg::flag("STRIX_QRTX_MOE_MXFP8_PROFILE", false);
    static double t_pro = 0, t_csr = 0, t_gu = 0, t_dn = 0, t_cm = 0;
    static unsigned prof_calls = 0;
    cudaEvent_t ev[6];
    if (prof) {
        for (int i = 0; i < 6; ++i) cudaEventCreate(&ev[i]);
        cudaEventRecord(ev[0], s);
    }
    prologue_kernel<<<rows, 256, 0, s>>>(v, clear_words, c.act_codes, c.act_scales);
    check(cudaGetLastError(), "mxfp8 prologue");
    if (prof) cudaEventRecord(ev[1], s);
    csr_count_kernel<<<kCsrBlocks, 256, 0, s>>>(v, rows, c.csr_counts, c.csr_fail);
    csr_scan_kernel<<<1, 256, 0, s>>>(v, rows, kCsrBlocks, c.csr_counts, c.csr_offsets, c.csr_fail);
    csr_scatter_kernel<<<kCsrBlocks, 256, 0, s>>>(v, rows, c.csr_offsets);
    check(cudaGetLastError(), "mxfp8 csr fast");
    if (prof) cudaEventRecord(ev[2], s);
    const unsigned tiles = native_mma::tile_bound(rows * top_k, experts, kBM);
    gate_up_kernel<<<dim3(ffn / 64U, tiles), kThreads, kSmemBytes, s>>>(
        lw->gate_codes, lw->gate_scales, lw->up_codes, lw->up_scales,
        c.act_codes, c.act_scales, c.down_codes, c.down_scales, v.csr);
    check(cudaGetLastError(), "mxfp8 gate/up");
    if (prof) cudaEventRecord(ev[3], s);
    down_kernel<<<dim3(hidden / kBN, tiles), kThreads, kSmemBytes, s>>>(
        lw->down_codes, lw->down_scales, c.down_codes, c.down_scales, v);
    check(cudaGetLastError(), "mxfp8 down");
    if (prof) cudaEventRecord(ev[4], s);
    if (wait_before_commit) check(cudaStreamWaitEvent(s, wait_before_commit, 0), "mxfp8 pre-commit wait");
    enqueue_commit(v, rows, record, s, injection);
    if (prof) {
        cudaEventRecord(ev[5], s);
        cudaEventSynchronize(ev[5]);
        float ms[5];
        for (int i = 0; i < 5; ++i) {
            cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
            cudaEventDestroy(ev[i]);
        }
        cudaEventDestroy(ev[5]);
        t_pro += ms[0]; t_csr += ms[1]; t_gu += ms[2]; t_dn += ms[3]; t_cm += ms[4];
        ++prof_calls;
        if (prof_calls % 40 == 0) {
            std::fprintf(stderr, "moe_mxfp8 prof (40L rows=%u): pro=%.2f csr=%.2f gate_up=%.2f down=%.2f commit=%.2f total=%.2f ms\n",
                         rows, t_pro, t_csr, t_gu, t_dn, t_cm, t_pro + t_csr + t_gu + t_dn + t_cm);
            t_pro = t_csr = t_gu = t_dn = t_cm = 0;
        }
    }
    return true;
}

}  // namespace moe_mxfp8
#endif

bool enqueue(const Rows& v, std::uint32_t rows, std::uint32_t clear_words, const Weights& w, const amdmath::Tables& tables,
             std::uint32_t* record, cudaStream_t s, bool moe_mma, const moe_slot_merge::CommitInjection* injection,
             cudaEvent_t wait_before_commit) {
    validate_expert_arithmetic(w,moe_mma);
    validate_route_storage(v, rows);
#if !defined(__HIPCC__)
    if (moe_mxfp8::try_enqueue(v, rows, clear_words, w, record, s, injection, wait_before_commit)) return moe_mma;
#endif
    if (v.route_bf16 && (native_types(w) || w.arithmetic==ExpertArithmetic::gsq_a8_dot4))
        qwen_route::require_composition(true, qwen_route::Composition::other_weight_pack);
    enqueue_prologue(v, rows, clear_words, s);
    const bool dispatched = enqueue_routed(v, rows, w, tables, s, moe_mma);
    enqueue_merge(v, rows, s);
    if (wait_before_commit) check(cudaStreamWaitEvent(s, wait_before_commit, 0), "MoE pre-commit wait");
    enqueue_commit(v, rows, record, s, injection);
    return dispatched;
}

}  // namespace strix::cuda::qwen_moe
