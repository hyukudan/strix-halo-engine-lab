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
// prologue: prefill_prologue<true> (probe.hip:159-173) with quantize_row<true> (probe.hip:41-73). One CTA per row; the
// group -> warp mapping differs from HIP (1024 threads) but each group is computed by one warp exactly as in HIP and the
// flags are an OR, so every byte is the same.
__global__ __launch_bounds__(256) void prologue_kernel(Rows v, std::uint32_t clear_words) {
    const std::uint32_t row = blockIdx.x, t = threadIdx.x, lane = t & 31U, wave = t >> 5;
    __shared__ __align__(16) signed char local_codes[hidden];
    __shared__ float local_deltas[hidden / 32U];
    __shared__ int local_sums[hidden / 32U];
    __shared__ unsigned route_bits, bad;
    if (t == 0) { route_bits = 0U; bad = 0U; }
    float* clear = at(v.accumulation, row);
    for (std::uint32_t i = t; i < clear_words; i += blockDim.x) clear[i] = 0.0F;
    __syncthreads();
    if (t < top_k && (at(v.routes, row)[t] >= experts || !finite(at(v.route_weights, row)[t]))) atomicOr(&route_bits, invalid_route);
    __syncthreads();
    if (route_bits == 0U) {
        const std::uint16_t* input = at(v.input, row);
        for (std::uint32_t group = wave; group < hidden / 32U; group += blockDim.x / 32U) {
            const std::uint32_t i = group * 32U + lane;
            float x = __uint_as_float(static_cast<unsigned>(input[i]) << 16U);
            if (!finite(x)) { atomicOr(&bad, nonfinite_activation); x = 0.0F; }
            float a = fabsf(x);
            for (int s = 16; s != 0; s /= 2) a = fmaxf(a, __shfl_xor_sync(0xffffffffU, a, s));
            float delta = a == 0.0F ? 1.0F : __fdiv_rn(a, 127.0F);
            if (!(delta > 0.0F) || !finite(delta)) { atomicOr(&bad, invalid_delta); delta = 1.0F; }
            const float rounded = rintf(__fdiv_rn(x, delta));
            const int code = static_cast<int>(fminf(127.0F, fmaxf(-127.0F, rounded)));
            local_codes[i] = static_cast<signed char>(code);
            int sum = code;
            for (int s = 16; s != 0; s /= 2) sum += __shfl_xor_sync(0xffffffffU, sum, s);
            if (lane == 0) { local_deltas[group] = delta; local_sums[group] = sum; }
        }
    }
    __syncthreads();
    const unsigned failure = route_bits | bad;
    if (route_bits == 0U && bad == 0U) {
        std::int8_t* codes = at(v.codes, row);
        for (std::uint32_t i = t; i < hidden / 16U; i += blockDim.x)
            reinterpret_cast<int4*>(codes)[i] = reinterpret_cast<const int4*>(local_codes)[i];
        for (std::uint32_t i = t; i < hidden / 32U; i += blockDim.x) { at(v.deltas, row)[i] = local_deltas[i]; at(v.sums, row)[i] = local_sums[i]; }
    }
    if (t == 0) *at(v.status, row) = failure;
}

// ---------------------------------------------------------------------------------------------------------------------
// csr: assemble_prefill_row_offsets_waves (known_rows.hip:460-532) with cap 16, transcribed (32 waves of 32 lanes; the AMD
// ballot/shfl peer loop becomes __match_any_sync, and a __syncwarp separates the position reads from the leader updates,
// which the AMD wave executes in lockstep). Also emits this port's tiles (runs of <= tcap assignments of one expert, cut at
// multiples of tcap of the expert's run). tcap is a compile-time trait: tile_rows (64) for every route, kWideRows (128) for
// the wide tensor-core form, so the tile arithmetic stays folded constants.
template <unsigned tcap> __global__ __launch_bounds__(1024) void csr_kernel(Rows v, std::uint32_t rows) {
    constexpr unsigned Waves = 32U, cap = hip_batch;
    const Csr& csr = v.csr;
    const unsigned t = threadIdx.x, lane = t & 31U, wave = t / 32U, count = rows * top_k, span = (count + Waves - 1U) / Waves;
    const unsigned first = wave * span, last = min(count, first + span);
    __shared__ unsigned position[Waves][256], n_of[512], scan[4][512], hist[16], failure, status, duplicates, maximum;
    if (t == 0) { failure = 0U; status = 0U; duplicates = 0U; maximum = 0U; }
    if (t < 16U) hist[t] = 0U;
    for (unsigned k = t; k < Waves * 256U; k += 1024U) position[k / 256U][k % 256U] = 0U;
    __syncthreads();
    const auto expert_at = [&](unsigned a) { return at(v.routes, a / top_k)[a % top_k]; };
    for (unsigned a = first + lane; a < last; a += 32U) {
        const unsigned e = expert_at(a);
        if (e >= experts || !finite(at(v.route_weights, a / top_k)[a % top_k])) atomicOr(&failure, invalid_route);
        else atomicAdd(&position[wave][e / 2U], 1U << (16U * (e & 1U)));
    }
    for (unsigned r = t; r < rows; r += 1024U) { const unsigned s = *at(v.status, r); if (s) atomicOr(&status, s); }
    __syncthreads();
    const auto fail_summary = [&] {
        if (t < 32U) csr.summary[t] = t == 0U ? failure | status : t == 3U ? count : t == 6U ? rows : t == 7U ? 1U : 0U;
        if (t == 0U) *csr.tile_count = 0U;
    };
    if (failure) { fail_summary(); return; }
    if (t < 256U) {
        unsigned lo = 0U, hi = 0U;
        for (unsigned w = 0; w < Waves; ++w) { const unsigned c = position[w][t]; position[w][t] = lo | hi << 16U; lo += c & 65535U; hi += c >> 16U; }
        if (lo > 65535U || hi > 65535U) atomicOr(&failure, invalid_route);
        n_of[2U * t] = lo; n_of[2U * t + 1U] = hi;
    }
    __syncthreads();
    if (failure) { fail_summary(); return; }
    const unsigned n = t < 512U ? n_of[t] : 0U, nb = (n + cap - 1U) / cap, nt = (n + tcap - 1U) / tcap;
    if (t < 512U) { scan[0][t] = n; scan[1][t] = n != 0U; scan[2][t] = nb; scan[3][t] = nt; }
    __syncthreads();
    for (unsigned d = 1U; d < 512U; d <<= 1U) {
        unsigned x[4] = {};
        if (t >= d && t < 512U) for (unsigned k = 0; k < 4U; ++k) x[k] = scan[k][t - d];
        __syncthreads();
        if (t >= d && t < 512U) for (unsigned k = 0; k < 4U; ++k) scan[k][t] += x[k];
        __syncthreads();
    }
    for (unsigned step = first; step < last; step += 32U) {
        const unsigned a = step + lane;
        const bool valid = a < last;
        const unsigned e = valid ? expert_at(a) : 0xffffffffU;
        const unsigned vm = __ballot_sync(0xffffffffU, valid);
        const unsigned peers = __match_any_sync(0xffffffffU, e) & vm;
        unsigned slot = 0U;
        if (valid) slot = scan[0][e] - n_of[e] + ((position[wave][e / 2U] >> (16U * (e & 1U))) & 65535U);
        __syncwarp();
        if (valid) {
            const unsigned below = peers & ((1U << lane) - 1U);
            const unsigned at_pos = slot + static_cast<unsigned>(__popc(below));
            csr.rows[at_pos] = a / top_k; csr.slots[at_pos] = a % top_k;
            if (below == 0U) atomicAdd(&position[wave][e / 2U], static_cast<unsigned>(__popc(peers)) << (16U * (e & 1U)));
        }
        __syncwarp();
    }
    __syncthreads();
    if (t < experts) {
        const unsigned off = scan[0][t] - n, touched = scan[1][t] - (n != 0U), batch = scan[2][t] - nb, tile = scan[3][t] - nt;
        csr.offsets[t] = off;
        if (t == experts - 1U) csr.offsets[experts] = off + n;
        if (n) {
            csr.touched[touched] = t; atomicMax(&maximum, n);
            for (unsigned b = 0; b < nb; ++b) {
                csr.batch_experts[batch + b] = t; csr.batch_begins[batch + b] = off + b * cap;
                atomicAdd(&hist[8U + min(8U, min(cap, n - b * cap)) - 1U], 1U);
            }
            for (unsigned b = 0; b < nt; ++b) { csr.tile_experts[tile + b] = t; csr.tile_begins[tile + b] = off + b * tcap; }
            unsigned unique = 0U, previous = 0xffffffffU;
            for (unsigned k = 0; k < n; ++k) { const unsigned r = csr.rows[off + k]; unique += r != previous; previous = r; }
            atomicAdd(&hist[min(8U, unique) - 1U], 1U); atomicAdd(&duplicates, n - unique);
        }
    }
    __syncthreads();
    if (t == 0U) { csr.batch_begins[scan[2][511]] = count; csr.tile_begins[scan[3][511]] = count; *csr.tile_count = scan[3][511]; }
    if (t < 32U)
        csr.summary[t] = t == 0U ? status : t == 1U ? scan[1][511] : t == 2U ? scan[2][511] : t == 3U ? count : t == 4U ? duplicates
            : t == 5U ? maximum : t == 6U ? rows : t == 7U ? 1U : t >= 8U && t < 24U ? hist[t - 8U] : 0U;
}

// ---------------------------------------------------------------------------------------------------------------------
// project: project_quantized_prefill_wmma<Q5K,16> (known_rows.hip:860-909) for a tile of <= 64 assignments of one expert and 64
// outputs of both gate and up. 16 warps: warp w covers rows 16*(w%4).. and outputs 16*(w/4).. of both matrices
// (2 n8 tiles each). Per (row, output) element and matrix, four chains acc[p] (p = pair of groups 2p, 2p+1 of a K block),
// K blocks ascending, per pair (gate_up_chains :831-840):
//   u0 = (d*sc0)*float(r0), v0 = (dm*mn0)*s0, t0 = u0 - v0; u1, v1, t1 likewise; c0 = e0*t0, c1 = e1*t1;
//   pair = c0 + c1; acc[p] = acc[p] + pair;      fold (Chains::fold :782-785): (acc0 + acc1) + (acc2 + acc3).
// Pipeline: cp.async of K block b+1 (codes, raw weight blocks, deltas/sums) while block b computes.

// Serial down_activation_quantize of a tile's g/u values (Gt, Ut: [tile_rows][OUTS] FP32): shared by the exact and the moe_mma
// project kernels (code motion only: the exact kernel's bytes are unchanged).
template <unsigned OUTS, unsigned THREADS>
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
        const float ex = amdmath::amd_expf(tables, -gv);
        const float hv = __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0F, ex)), uv);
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
        const float delta = x == 0.0F || tiny ? 1.0F : __fdiv_rn(x, 127.0F);
        const float rounded = tiny ? 0.0F : rintf(__fdiv_rn(hv, delta));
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
     project_activation_tile<OUTS,THREADS>(g,u,v,tables,rows,slots,count,out);
 }
 template<bool BF> __device__ static void route_store(float* p,std::uint64_t index,float v) { moe_route_store<BF>(p,index,v); }
 __device__ static float native_activation(float g,float u) { return g/(1.0F+expf(-g))*u; }
};
using Q4Source=weight::OperandSource<weight::GgmlTag<12>,weight::SignedA8Tag,OperandArch,weight::CudaFourChainImma>;
using Q5Source=weight::OperandSource<weight::GgmlTag<13>,weight::SignedA8Tag,OperandArch,weight::CudaFourChainImma>;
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
    if (rows <= (moe_mma ? kRowsMax : core::decode_rows_max()) && decode_rows_enabled()) {
        const dim3 grid(csr_sizes(rows).max_tiles, ffn / 32U);
        if (w.gate_type == type_q5_k) project_rows_kernel<Q5Source, MoeBinding><<<grid, 1024, 0, s>>>(w.gate, w.up, v, tables);
        else if (w.gate_type == type_q4_k) project_rows_kernel<Q4Source, MoeBinding><<<grid, 1024, 0, s>>>(w.gate, w.up, v, tables);
        else throw std::invalid_argument("MoE gate type");
        check(cudaGetLastError(), "MoE gate/up rows");
        return;
    }
    if (moe_mma) {
        constexpr unsigned MT = MOE_FP_MT, NW = MOE_FP_NW;
        const dim3 grid(csr_sizes(rows).max_tiles, ffn / (16U * NW));
        if (w.gate_type == type_q5_k) {
            using L = FastProjLayout<Q5Source, MT, NW>;
            static bool once = (set_smem(project_fast_kernel<Q5Source, MoeBinding, MT, NW>, L::total), true); (void)once;
            project_fast_kernel<Q5Source, MoeBinding, MT, NW><<<grid, L::THREADS, L::total, s>>>(w.gate, w.up, v, tables);
        } else if (w.gate_type == type_q4_k) {
            using L = FastProjLayout<Q4Source, MT, NW>;
            static bool once = (set_smem(project_fast_kernel<Q4Source, MoeBinding, MT, NW>, L::total), true); (void)once;
            project_fast_kernel<Q4Source, MoeBinding, MT, NW><<<grid, L::THREADS, L::total, s>>>(w.gate, w.up, v, tables);
        } else throw std::invalid_argument("MoE gate type");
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
        else throw std::invalid_argument("MoE down type");
        check(cudaGetLastError(), "MoE down rows");
        return;
    }
    if (moe_mma) {
        constexpr unsigned MT = MOE_FD_MT, NW = MOE_FD_NW;
        const dim3 grid(csr_sizes(rows).max_tiles, hidden / (16U * NW));
        if (w.down_type == type_q5_1) {
            using L = FastDownLayout<Q51Source, MT, NW>;
            static bool once = (set_smem(down_fast_kernel<Q51Source, MoeBinding, RouteBF16, MT, NW>, L::total), true); (void)once;
            down_fast_kernel<Q51Source, MoeBinding, RouteBF16, MT, NW><<<grid, L::THREADS, L::total, s>>>(w.down, v);
        } else if (w.down_type == type_q8_0) {
            using L = FastDownLayout<Q8Source, MT, NW>;
            static bool once = (set_smem(down_fast_kernel<Q8Source, MoeBinding, RouteBF16, MT, NW>, L::total), true); (void)once;
            down_fast_kernel<Q8Source, MoeBinding, RouteBF16, MT, NW><<<grid, L::THREADS, L::total, s>>>(w.down, v);
        } else throw std::invalid_argument("MoE down type");
        check(cudaGetLastError(), "MoE down moe_mma");
        return;
    }
    const dim3 grid(csr_sizes(rows).max_tiles, hidden / kDownOuts);
    if (w.down_type == type_q5_1) {
        static bool once = (set_smem(down_kernel<Q51Source, MoeBinding, RouteBF16>, DownLayout<Q51Source>::total), true); (void)once;
        down_kernel<Q51Source, MoeBinding, RouteBF16><<<grid, kDownThreads, DownLayout<Q51Source>::total, s>>>(w.down, v);
    } else if (w.down_type == type_q8_0) {
        static bool once = (set_smem(down_kernel<Q8Source, MoeBinding, RouteBF16>, DownLayout<Q8Source>::total), true); (void)once;
        down_kernel<Q8Source, MoeBinding, RouteBF16><<<grid, kDownThreads, DownLayout<Q8Source>::total, s>>>(w.down, v);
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
    const bool a8_down = w.down_type == type_q5_1 || w.down_type == type_q8_0;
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
    if (decode)
        mt::turbo_project_kernel<G, MoeBinding, native_mma::kDecodeMBlocks, native_mma::kDecodeAhead>
            <<<grid, mt::kTurboThreads, 0, s>>>(w.gate, w.up, v, tables);
    else mt::turbo_project_kernel<G, MoeBinding><<<grid, mt::kTurboThreads, 0, s>>>(w.gate, w.up, v, tables);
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

// One warp per 32-element sub-block of Q4_K. Grid: (cdiv(total_blocks32, 8), 1), 256 threads.
__global__ __launch_bounds__(256) void transcode_q4k_kernel(
    const std::uint8_t* __restrict__ src, std::uint8_t* __restrict__ dst_codes,
    std::uint8_t* __restrict__ dst_scales, std::uint64_t total_blocks32) {
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint64_t blk = static_cast<std::uint64_t>(blockIdx.x) * 8U + (threadIdx.x >> 5U);
    if (blk >= total_blocks32) return;
    const std::uint64_t super = blk >> 3U;
    const unsigned sub = static_cast<unsigned>(blk & 7U);
    const std::uint8_t* x = src + super * 144ULL;
    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(x[0]) | (static_cast<unsigned short>(x[1]) << 8U)));
    const float min = __half2float(__ushort_as_half(static_cast<unsigned short>(x[2]) | (static_cast<unsigned short>(x[3]) << 8U)));
    std::uint8_t sc, m;
    q4k_scale_min(static_cast<int>(sub), x + 4, sc, m);
    const float d1 = d * static_cast<float>(sc);
    const float m1 = min * static_cast<float>(m);
    const std::uint8_t qb = x[16U + 32U * (sub >> 1U) + lane];
    const float val = d1 * static_cast<float>((sub & 1U) ? (qb >> 4U) : (qb & 0x0FU)) - m1;
    float amax = fabsf(val);
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, delta));
    const std::uint8_t e = ue8m0_from_amax(amax);
    const float inv = ue8m0_inv(e);
    dst_codes[blk * 32ULL + lane] = e4m3_rn_satfinite(val * inv);
    if (lane == 0U) dst_scales[blk] = e;
}

// One warp per 32-element block of Q5_1. Grid: (cdiv(total_blocks32, 8), 1), 256 threads.
__global__ __launch_bounds__(256) void transcode_q51_kernel(
    const std::uint8_t* __restrict__ src, std::uint8_t* __restrict__ dst_codes,
    std::uint8_t* __restrict__ dst_scales, std::uint64_t total_blocks32) {
    const std::uint32_t lane = threadIdx.x & 31U;
    const std::uint64_t blk = static_cast<std::uint64_t>(blockIdx.x) * 8U + (threadIdx.x >> 5U);
    if (blk >= total_blocks32) return;
    const std::uint8_t* x = src + blk * 24ULL;
    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(x[0]) | (static_cast<unsigned short>(x[1]) << 8U)));
    const float m = __half2float(__ushort_as_half(static_cast<unsigned short>(x[2]) | (static_cast<unsigned short>(x[3]) << 8U)));
    const std::uint32_t qh = *reinterpret_cast<const std::uint32_t*>(x + 4);
    const std::uint8_t* qs = x + 8;
    int q;
    if (lane < 16U) q = static_cast<int>((qs[lane] & 0x0FU) | (((qh >> lane) << 4U) & 0x10U));
    else {
        const unsigned j = lane - 16U;
        q = static_cast<int>((qs[j] >> 4U) | ((qh >> (j + 12U)) & 0x10U));
    }
    const float val = d * static_cast<float>(q) + m;
    float amax = fabsf(val);
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, delta));
    const std::uint8_t e = ue8m0_from_amax(amax);
    const float inv = ue8m0_inv(e);
    dst_codes[blk * 32ULL + lane] = e4m3_rn_satfinite(val * inv);
    if (lane == 0U) dst_scales[blk] = e;
}

// Clear accumulation, validate routes, quantize BF16 input -> E4M3 + UE8M0. One CTA per row (256 threads = 8 warps).
// Vectorized float4 clear overlapped with route validation before a single barrier.
__global__ __launch_bounds__(256, 4) void prologue_kernel(
    Rows v, std::uint32_t clear_words, std::uint8_t* __restrict__ act_codes,
    std::uint8_t* __restrict__ act_scales) {
    const std::uint32_t row = blockIdx.x, t = threadIdx.x, lane = t & 31U, wave = t >> 5U;
    __shared__ unsigned route_bits, bad;
    if (t == 0U) { route_bits = 0U; bad = 0U; }
    float* clear = at(v.accumulation, row);
    if ((clear_words & 3U) == 0U && ((reinterpret_cast<std::uintptr_t>(clear) & 15U) == 0U)) {
        const std::uint32_t w4 = clear_words >> 2U;
        float4* c4 = reinterpret_cast<float4*>(clear);
        const float4 z = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        for (std::uint32_t i = t; i < w4; i += 256U) c4[i] = z;
    } else {
        for (std::uint32_t i = t; i < clear_words; i += 256U) clear[i] = 0.0F;
    }
    if (t < top_k && (at(v.routes, row)[t] >= experts || !finite(at(v.route_weights, row)[t])))
        atomicOr(&route_bits, invalid_route);
    __syncthreads();
    if (route_bits == 0U) {
        const std::uint16_t* input = at(v.input, row);
        std::uint8_t* dst_c = act_codes + static_cast<std::size_t>(row) * hidden;
        std::uint8_t* dst_s = act_scales + static_cast<std::size_t>(row) * (hidden / kBlock);
        for (std::uint32_t grp = wave; grp < hidden / kBlock; grp += 8U) {
            const std::uint32_t col = grp * kBlock + lane;
            float x = __uint_as_float(static_cast<unsigned>(input[col]) << 16U);
            if (!finite(x)) { atomicOr(&bad, nonfinite_activation); x = 0.0F; }
            float amax = fabsf(x);
#pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, delta));
            const std::uint8_t e = ue8m0_from_amax(amax);
            const float inv = ue8m0_inv(e);
            dst_c[col] = e4m3_rn_satfinite(x * inv);
            if (lane == 0U) dst_s[grp] = e;
        }
    }
    __syncthreads();
    if (t == 0U) *at(v.status, row) = route_bits | bad;
}

// Multi-CTA parallel CSR builder for moe_mxfp8 (eliminates the single-SM csr_kernel<128> bottleneck).
constexpr unsigned kCsrBlocks = 64U;

__global__ __launch_bounds__(256) void csr_count_kernel(
    Rows v, std::uint32_t rows, unsigned* __restrict__ block_counts, unsigned* __restrict__ fail_status) {
    __shared__ unsigned hist[experts];
    __shared__ unsigned fail_s, stat_s;
    const unsigned t = threadIdx.x;
    hist[t] = 0U;
    if (t == 0U) { fail_s = 0U; stat_s = 0U; }
    __syncthreads();
    const unsigned count = rows * top_k;
    const unsigned per_blk = (count + gridDim.x - 1U) / gridDim.x;
    const unsigned a0 = blockIdx.x * per_blk;
    const unsigned a1 = min(count, a0 + per_blk);
    for (unsigned a = a0 + t; a < a1; a += 256U) {
        const unsigned r = a / top_k, s = a % top_k;
        const unsigned e = at(v.routes, r)[s];
        if (e >= experts || !finite(at(v.route_weights, r)[s])) atomicOr(&fail_s, invalid_route);
        else atomicAdd(&hist[e], 1U);
    }
    const unsigned r_per = (rows + gridDim.x - 1U) / gridDim.x;
    const unsigned r0 = blockIdx.x * r_per;
    const unsigned r1 = min(rows, r0 + r_per);
    for (unsigned r = r0 + t; r < r1; r += 256U) {
        const unsigned st = *at(v.status, r);
        if (st) atomicOr(&stat_s, st);
    }
    __syncthreads();
    block_counts[static_cast<std::size_t>(blockIdx.x) * experts + t] = hist[t];
    if (t == 0U && (fail_s || stat_s)) {
        if (fail_s) atomicOr(&fail_status[0], fail_s);
        if (stat_s) atomicOr(&fail_status[1], stat_s);
    }
}

__global__ __launch_bounds__(256) void csr_scan_kernel(
    Rows v, std::uint32_t rows, unsigned num_blocks,
    const unsigned* __restrict__ block_counts, unsigned* __restrict__ block_offsets,
    unsigned* __restrict__ fail_status) {
    if constexpr (experts == 256U) {
    const unsigned e = threadIdx.x, lane = e & 31U, warp = e >> 5U;
    const Csr& csr = v.csr;
    const unsigned count = rows * top_k;
    unsigned sum = 0U;
    for (unsigned b = 0; b < num_blocks; ++b) {
        const std::size_t idx = static_cast<std::size_t>(b) * experts + e;
        block_offsets[idx] = sum;
        sum += block_counts[idx];
    }
    const unsigned nt = (sum + kBM - 1U) / kBM;
    // Warp-inclusive scan of (sum, nt)
    unsigned w_sum = sum, w_nt = nt;
#pragma unroll
    for (unsigned d = 1; d < 32U; d <<= 1U) {
        const unsigned s_up = __shfl_up_sync(0xFFFFFFFFU, w_sum, d);
        const unsigned t_up = __shfl_up_sync(0xFFFFFFFFU, w_nt, d);
        if (lane >= d) { w_sum += s_up; w_nt += t_up; }
    }
    __shared__ unsigned ws_arr[8], wt_arr[8];
    if (lane == 31U) { ws_arr[warp] = w_sum; wt_arr[warp] = w_nt; }
    __syncthreads();
    if (warp == 0U) {
        unsigned bs = lane < 8U ? ws_arr[lane] : 0U;
        unsigned bt = lane < 8U ? wt_arr[lane] : 0U;
#pragma unroll
        for (unsigned d = 1; d < 8U; d <<= 1U) {
            const unsigned s_up = __shfl_up_sync(0xFFFFFFFFU, bs, d);
            const unsigned t_up = __shfl_up_sync(0xFFFFFFFFU, bt, d);
            if (lane >= d) { bs += s_up; bt += t_up; }
        }
        if (lane < 8U) { ws_arr[lane] = bs; wt_arr[lane] = bt; }
    }
    __syncthreads();
    const unsigned prev_ws = warp > 0U ? ws_arr[warp - 1U] : 0U;
    const unsigned prev_wt = warp > 0U ? wt_arr[warp - 1U] : 0U;
    const unsigned off = prev_ws + w_sum - sum;
    const unsigned tbase = prev_wt + w_nt - nt;
    const unsigned total_tiles = wt_arr[7];
    csr.offsets[e] = off;
    if (e == 0U) {
        const unsigned fail = fail_status[0];
        const unsigned stat = fail_status[1];
        csr.offsets[experts] = count;
        csr.summary[0] = fail | stat;
        csr.summary[3] = count;
        csr.summary[6] = rows;
        csr.summary[7] = 1U;
        *csr.tile_count = fail ? 0U : total_tiles;
        csr.tile_begins[total_tiles] = count;
        fail_status[0] = 0U;
        fail_status[1] = 0U;
    }
    for (unsigned b = 0; b < num_blocks; ++b) {
        block_offsets[static_cast<std::size_t>(b) * experts + e] += off;
    }
    for (unsigned j = 0; j < nt; ++j) {
        csr.tile_experts[tbase + j] = e;
        csr.tile_begins[tbase + j] = off + j * kBM;
    }
    }
}

__global__ __launch_bounds__(256) void csr_scatter_kernel(
    Rows v, std::uint32_t rows, const unsigned* __restrict__ block_offsets) {
    if (v.csr.summary[0] & invalid_route) return;
    __shared__ unsigned pos[experts];
    const unsigned t = threadIdx.x, lane = t & 31U;
    pos[t] = block_offsets[static_cast<std::size_t>(blockIdx.x) * experts + t];
    __syncthreads();
    const unsigned count = rows * top_k;
    const unsigned per_blk = (count + gridDim.x - 1U) / gridDim.x;
    const unsigned a0 = blockIdx.x * per_blk;
    const unsigned a1 = min(count, a0 + per_blk);
    const unsigned aligned_end = a0 + ((a1 - a0 + 31U) & ~31U);
    for (unsigned step = a0; step < aligned_end; step += 256U) {
        const unsigned a = step + t;
        const bool valid = a < a1;
        const unsigned e = valid ? at(v.routes, a / top_k)[a % top_k] : 0xFFFFFFFFU;
        const unsigned vm = __ballot_sync(0xFFFFFFFFU, valid);
        const unsigned peers = __match_any_sync(0xFFFFFFFFU, e) & vm;
        const unsigned below = peers & ((1U << lane) - 1U);
        unsigned base_p = 0U;
        if (valid && below == 0U) base_p = atomicAdd(&pos[e], static_cast<unsigned>(__popc(peers)));
        if (valid) {
            const unsigned leader = __ffs(peers) - 1U;
            const unsigned slot_p = __shfl_sync(0xFFFFFFFFU, base_p, static_cast<int>(leader)) + static_cast<unsigned>(__popc(below));
            v.csr.rows[slot_p] = a / top_k;
            v.csr.slots[slot_p] = a % top_k;
        }
    }
}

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

// Grid: (ffn / 64, max_tiles). Each CTA computes 64 gate + 64 up outputs for <= 128 rows in one CSR tile
// (2 x 64-row subtiles sharing every weight load from GDDR7 and registers),
// fuses SwiGLU and quantizes the 64 outputs directly to E4M3 + UE8M0 for the down projection.
__global__ __launch_bounds__(kThreads, 2) void gate_up_kernel(
    const std::uint8_t* __restrict__ gate_codes, const std::uint8_t* __restrict__ gate_scales,
    const std::uint8_t* __restrict__ up_codes, const std::uint8_t* __restrict__ up_scales,
    const std::uint8_t* __restrict__ act_codes, const std::uint8_t* __restrict__ act_scales,
    std::uint8_t* __restrict__ down_codes, std::uint8_t* __restrict__ down_scales,
    Csr csr) {
    if ((csr.summary[0] & ~projection_nonfinite) || blockIdx.y >= *csr.tile_count) return;
    const unsigned tile = blockIdx.y;
    const unsigned begin = csr.tile_begins[tile];
    const unsigned count = csr.tile_begins[tile + 1U] - begin;
    const unsigned expert = csr.tile_experts[tile];
    const unsigned out0 = blockIdx.x * 64U;
    const unsigned thread = threadIdx.x, lane = thread & 31U, warp = thread >> 5U;
    const unsigned wg = warp >> 1U;  // 0..3 row warp (16 rows per subtile)
    const unsigned wc = warp & 1U;   // 0..1 col warp (32 gate + 32 up outputs)
    const unsigned row_base0 = wg * 16U;
    const unsigned row_base1 = kBMSub + wg * 16U;
    const unsigned live_n0 = count > row_base0 ? min(2U, (count - row_base0 + 7U) / 8U) : 0U;
    const unsigned live_n1 = count > row_base1 ? min(2U, (count - row_base1 + 7U) / 8U) : 0U;
    const bool has_sub1 = count > kBMSub;

    extern __shared__ __align__(16) std::uint8_t smem[];
    const std::uint32_t base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));

    constexpr unsigned kCodeChunks = (8U * kStageRows + kThreads - 1U) / kThreads;  // 8
    constexpr unsigned kScaleChunks = (kStageRows + kThreads - 1U) / kThreads;      // 1
    constexpr std::size_t kScaleRow = hidden / kBlock;
    constexpr std::size_t kExpMatBytes = static_cast<std::size_t>(ffn) * hidden;
    constexpr std::size_t kExpScaleBytes = static_cast<std::size_t>(ffn) * kScaleRow;
    const std::uint8_t* eg_c = gate_codes + static_cast<std::size_t>(expert) * kExpMatBytes;
    const std::uint8_t* eg_s = gate_scales + static_cast<std::size_t>(expert) * kExpScaleBytes;
    const std::uint8_t* eu_c = up_codes + static_cast<std::size_t>(expert) * kExpMatBytes;
    const std::uint8_t* eu_s = up_scales + static_cast<std::size_t>(expert) * kExpScaleBytes;

    const std::uint8_t* code_src[kCodeChunks];
    std::uint32_t code_dst[kCodeChunks];
    unsigned code_issue_mask = 0U, code_ok_mask = 0U;
#pragma unroll
    for (unsigned j = 0; j < kCodeChunks; ++j) {
        const unsigned c = thread + kThreads * j, r = c >> 3U, part = c & 7U;
        const bool ci = c < 8U * kStageRows;
        bool co = ci;
        code_src[j] = eg_c;
        code_dst[j] = base + r * kRowBytes + 16U * part;
        if (!ci) continue;
        bool keep = true;
        if (r < kBN) {
            const unsigned cgrp = r >> 6U;
            const unsigned sub = r & 63U;
            const bool is_up = sub >= 32U;
            const unsigned o = out0 + cgrp * 32U + (is_up ? sub - 32U : sub);
            code_src[j] = (is_up ? eu_c : eg_c) + static_cast<std::size_t>(o) * hidden + 16U * part;
        } else {
            const unsigned ar = r - kBN;
            co = ar < count;
            keep = ar < ((count + 7U) & ~7U);
            const unsigned orig_r = csr.rows[begin + (co ? ar : 0U)];
            code_src[j] = act_codes + static_cast<std::size_t>(orig_r) * hidden + 16U * part;
        }
        if (keep) code_issue_mask |= (1U << j);
        if (co) code_ok_mask |= (1U << j);
    }
    const std::uint8_t* scale_src[kScaleChunks];
    std::uint32_t scale_dst[kScaleChunks];
    unsigned scale_issue_mask = 0U, scale_ok_mask = 0U;
#pragma unroll
    for (unsigned j = 0; j < kScaleChunks; ++j) {
        const unsigned r = thread + kThreads * j;
        const bool si = r < kStageRows;
        bool so = si, keep = si;
        scale_src[j] = eg_s;
        scale_dst[j] = base + r * kRowBytes + kScaleOffset;
        if (!si) continue;
        if (r < kBN) {
            const unsigned cgrp = r >> 6U;
            const unsigned sub = r & 63U;
            const bool is_up = sub >= 32U;
            const unsigned o = out0 + cgrp * 32U + (is_up ? sub - 32U : sub);
            scale_src[j] = (is_up ? eu_s : eg_s) + static_cast<std::size_t>(o) * kScaleRow;
        } else {
            const unsigned ar = r - kBN;
            so = ar < count;
            keep = ar < ((count + 7U) & ~7U);
            const unsigned orig_r = csr.rows[begin + (so ? ar : 0U)];
            scale_src[j] = act_scales + static_cast<std::size_t>(orig_r) * kScaleRow;
        }
        if (keep) scale_issue_mask |= (1U << j);
        if (so) scale_ok_mask |= (1U << j);
    }
    const auto load = [&](unsigned stage, unsigned slot) {
        const unsigned offset = slot * kStageBytes;
#pragma unroll
        for (unsigned j = 0; j < kCodeChunks; ++j)
            if (code_issue_mask & (1U << j)) cp_async16_zfill(code_dst[j] + offset, code_src[j] + static_cast<std::size_t>(kBK) * stage, (code_ok_mask & (1U << j)) != 0U);
#pragma unroll
        for (unsigned j = 0; j < kScaleChunks; ++j)
            if (scale_issue_mask & (1U << j)) cp_async4_zfill(scale_dst[j] + offset, scale_src[j] + static_cast<std::size_t>(kBlocksPerStage) * stage, (scale_ok_mask & (1U << j)) != 0U);
    };

    const unsigned g = lane >> 2U, t = lane & 3U;
    unsigned a_off[4], sa_off[4], b_off[2][2], sb_off[2][2];
#pragma unroll
    for (unsigned mt = 0; mt < 4U; ++mt) {
        const unsigned wr = wc * 64U + mt * 16U + g;
        a_off[mt] = wr * kRowBytes + 4U * t;
        sa_off[mt] = (wc * 64U + mt * 16U + g + 8U * (lane & 1U)) * kRowBytes + kScaleOffset;
    }
#pragma unroll
    for (unsigned ms = 0; ms < 2U; ++ms) {
#pragma unroll
        for (unsigned nt = 0; nt < 2U; ++nt) {
            const unsigned br = kBN + ms * kBMSub + wg * 16U + 8U * nt + g;
            b_off[ms][nt] = br * kRowBytes + 4U * t;
            sb_off[ms][nt] = br * kRowBytes + kScaleOffset;
        }
    }

    constexpr unsigned kNumStages = hidden / kBK;
    float acc0[4][2][4]{}, acc1[4][2][4]{};
    load(0U, 0U);
    cp_async_commit();
    for (unsigned s = 0; s < kNumStages; ++s) {
        cp_async_wait<0>();
        __syncthreads();
        if (s + 1U < kNumStages) { load(s + 1U, (s + 1U) & 1U); cp_async_commit(); }
        if (live_n0 == 0U && live_n1 == 0U) continue;
        const std::uint8_t* st = smem + (s & 1U) * kStageBytes;
        unsigned sa_w[4], sb_w0[2], sb_w1[2];
#pragma unroll
        for (unsigned mt = 0; mt < 4U; ++mt) sa_w[mt] = *reinterpret_cast<const unsigned*>(st + sa_off[mt]);
#pragma unroll
        for (unsigned nt = 0; nt < 2U; ++nt) {
            if (nt < live_n0) sb_w0[nt] = *reinterpret_cast<const unsigned*>(st + sb_off[0][nt]);
            if (nt < live_n1) sb_w1[nt] = *reinterpret_cast<const unsigned*>(st + sb_off[1][nt]);
        }
#pragma unroll
        for (unsigned kb = 0; kb < kBlocksPerStage; ++kb) {
            unsigned af[4][4];
#pragma unroll
            for (unsigned mt = 0; mt < 4U; ++mt) {
                const std::uint8_t* p = st + a_off[mt] + 32U * kb;
                af[mt][0] = *reinterpret_cast<const unsigned*>(p);
                af[mt][1] = *reinterpret_cast<const unsigned*>(p + 8U * kRowBytes);
                af[mt][2] = *reinterpret_cast<const unsigned*>(p + 16U);
                af[mt][3] = *reinterpret_cast<const unsigned*>(p + 8U * kRowBytes + 16U);
            }
#pragma unroll
            for (unsigned nt = 0; nt < 2U; ++nt) {
                if (nt < live_n0) {
                    const std::uint8_t* p = st + b_off[0][nt] + 32U * kb;
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(p);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(p + 16U);
                    const unsigned sb = sb_w0[nt] >> (8U * kb);
#pragma unroll
                    for (unsigned mt = 0; mt < 4U; ++mt)
                        mma_mxfp8(acc0[mt][nt], af[mt], b0, b1, sa_w[mt] >> (8U * kb), sb);
                }
                if (has_sub1 && nt < live_n1) {
                    const std::uint8_t* p = st + b_off[1][nt] + 32U * kb;
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(p);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(p + 16U);
                    const unsigned sb = sb_w1[nt] >> (8U * kb);
#pragma unroll
                    for (unsigned mt = 0; mt < 4U; ++mt)
                        mma_mxfp8(acc1[mt][nt], af[mt], b0, b1, sa_w[mt] >> (8U * kb), sb);
                }
            }
        }
    }
    cp_async_wait<0>();
    __syncthreads();  // reuse smem for coalesced uint4 down_codes staging

    std::uint8_t* sc_out = smem;  // [128][64] bytes
    const auto stage_sub = [&](const float (&acc)[4][2][4], unsigned rbase, unsigned live_n) {
        if (live_n == 0U) return;
#pragma unroll
        for (unsigned nt = 0; nt < 2U; ++nt) {
            if (nt >= live_n) continue;
#pragma unroll
            for (unsigned z = 0; z < 2U; ++z) {
                const unsigned local_r = rbase + 8U * nt + 2U * t + z;
                float vals[2][2];
                float amax = 0.0F;
#pragma unroll
                for (unsigned mt = 0; mt < 2U; ++mt) {
#pragma unroll
                    for (unsigned h = 0; h < 2U; ++h) {
                        const unsigned j = z + 2U * h;
                        const float gv = acc[mt][nt][j];
                        const float uv = acc[mt + 2U][nt][j];
                        const float v = (gv / (1.0F + __expf(-gv))) * uv;
                        vals[mt][h] = v;
                        amax = fmaxf(amax, fabsf(v));
                    }
                }
#pragma unroll
                for (int delta = 4; delta <= 16; delta <<= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, delta));
                if (local_r >= count) continue;
                const std::uint8_t e = ue8m0_from_amax(amax);
                const float inv = ue8m0_inv(e);
                std::uint8_t* sr = sc_out + local_r * 64U + wc * 32U;
#pragma unroll
                for (unsigned mt = 0; mt < 2U; ++mt) {
#pragma unroll
                    for (unsigned h = 0; h < 2U; ++h) {
                        sr[mt * 16U + h * 8U + g] = e4m3_rn_satfinite(vals[mt][h] * inv);
                    }
                }
                if (g == 0U) {
                    const std::size_t sidx = static_cast<std::size_t>(begin + local_r);
                    down_scales[sidx * (ffn / kBlock) + (out0 + wc * 32U) / kBlock] = e;
                }
            }
        }
    };
    stage_sub(acc0, row_base0, live_n0);
    if (has_sub1) stage_sub(acc1, row_base1, live_n1);
    __syncthreads();
    // 4 uint4 (64B) per row -> 2 rows per iteration with 256 threads
    for (unsigned idx = thread; idx < count * 4U; idx += kThreads) {
        const unsigned lr = idx >> 2U, p = idx & 3U;
        const std::size_t sidx = static_cast<std::size_t>(begin + lr);
        *reinterpret_cast<uint4*>(down_codes + sidx * ffn + out0 + p * 16U) =
            *reinterpret_cast<const uint4*>(sc_out + lr * 64U + p * 16U);
    }
}

// Grid: (hidden / 128, max_tiles). Computes 128 hidden outputs for <= 128 rows in one CSR tile
// (2 x 64-row subtiles sharing every weight load!) and uses non-returning red.relaxed.gpu.global.add.f32.
__global__ __launch_bounds__(kThreads, 2) void down_kernel(
    const std::uint8_t* __restrict__ w_codes, const std::uint8_t* __restrict__ w_scales,
    const std::uint8_t* __restrict__ act_codes, const std::uint8_t* __restrict__ act_scales,
    Rows v) {
    const Csr& csr = v.csr;
    if ((csr.summary[0] & ~projection_nonfinite) || blockIdx.y >= *csr.tile_count) return;
    const unsigned tile = blockIdx.y;
    const unsigned begin = csr.tile_begins[tile];
    const unsigned count = csr.tile_begins[tile + 1U] - begin;
    const unsigned expert = csr.tile_experts[tile];
    const unsigned out0 = blockIdx.x * kBN;
    const unsigned thread = threadIdx.x, lane = thread & 31U, warp = thread >> 5U;
    const unsigned wg = warp >> 1U;
    const unsigned wc = warp & 1U;
    const unsigned row_base0 = wg * 16U;
    const unsigned row_base1 = kBMSub + wg * 16U;
    const unsigned live_n0 = count > row_base0 ? min(2U, (count - row_base0 + 7U) / 8U) : 0U;
    const unsigned live_n1 = count > row_base1 ? min(2U, (count - row_base1 + 7U) / 8U) : 0U;
    const bool has_sub1 = count > kBMSub;

    extern __shared__ __align__(16) std::uint8_t smem[];
    const std::uint32_t base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));

    constexpr unsigned kCodeChunks = (8U * kStageRows + kThreads - 1U) / kThreads;
    constexpr unsigned kScaleChunks = (kStageRows + kThreads - 1U) / kThreads;
    constexpr std::size_t kScaleRow = ffn / kBlock;
    const std::uint8_t* ew_c = w_codes + static_cast<std::size_t>(expert) * hidden * ffn;
    const std::uint8_t* ew_s = w_scales + static_cast<std::size_t>(expert) * hidden * kScaleRow;

    const std::uint8_t* code_src[kCodeChunks];
    std::uint32_t code_dst[kCodeChunks];
    unsigned code_issue_mask = 0U, code_ok_mask = 0U;
#pragma unroll
    for (unsigned j = 0; j < kCodeChunks; ++j) {
        const unsigned c = thread + kThreads * j, r = c >> 3U, part = c & 7U;
        const bool ci = c < 8U * kStageRows;
        bool co = ci, keep = ci;
        code_src[j] = ew_c;
        code_dst[j] = base + r * kRowBytes + 16U * part;
        if (!ci) continue;
        if (r < kBN) {
            code_src[j] = ew_c + static_cast<std::size_t>(out0 + r) * ffn + 16U * part;
        } else {
            const unsigned ar = r - kBN;
            co = ar < count;
            keep = ar < ((count + 7U) & ~7U);
            const std::size_t arow = static_cast<std::size_t>(begin + (co ? ar : 0U));
            code_src[j] = act_codes + arow * ffn + 16U * part;
        }
        if (keep) code_issue_mask |= (1U << j);
        if (co) code_ok_mask |= (1U << j);
    }
    const std::uint8_t* scale_src[kScaleChunks];
    std::uint32_t scale_dst[kScaleChunks];
    unsigned scale_issue_mask = 0U, scale_ok_mask = 0U;
#pragma unroll
    for (unsigned j = 0; j < kScaleChunks; ++j) {
        const unsigned r = thread + kThreads * j;
        const bool si = r < kStageRows;
        bool so = si, keep = si;
        scale_src[j] = ew_s;
        scale_dst[j] = base + r * kRowBytes + kScaleOffset;
        if (!si) continue;
        if (r < kBN) {
            scale_src[j] = ew_s + static_cast<std::size_t>(out0 + r) * kScaleRow;
        } else {
            const unsigned ar = r - kBN;
            so = ar < count;
            keep = ar < ((count + 7U) & ~7U);
            const std::size_t arow = static_cast<std::size_t>(begin + (so ? ar : 0U));
            scale_src[j] = act_scales + arow * kScaleRow;
        }
        if (keep) scale_issue_mask |= (1U << j);
        if (so) scale_ok_mask |= (1U << j);
    }
    const auto load = [&](unsigned stage, unsigned slot) {
        const unsigned offset = slot * kStageBytes;
#pragma unroll
        for (unsigned j = 0; j < kCodeChunks; ++j)
            if (code_issue_mask & (1U << j)) cp_async16_zfill(code_dst[j] + offset, code_src[j] + static_cast<std::size_t>(kBK) * stage, (code_ok_mask & (1U << j)) != 0U);
#pragma unroll
        for (unsigned j = 0; j < kScaleChunks; ++j)
            if (scale_issue_mask & (1U << j)) cp_async4_zfill(scale_dst[j] + offset, scale_src[j] + static_cast<std::size_t>(kBlocksPerStage) * stage, (scale_ok_mask & (1U << j)) != 0U);
    };

    const unsigned g = lane >> 2U, t = lane & 3U;
    unsigned a_off[4], sa_off[4], b_off[2][2], sb_off[2][2];
#pragma unroll
    for (unsigned mt = 0; mt < 4U; ++mt) {
        const unsigned wr = wc * 64U + mt * 16U + g;
        a_off[mt] = wr * kRowBytes + 4U * t;
        sa_off[mt] = (wc * 64U + mt * 16U + g + 8U * (lane & 1U)) * kRowBytes + kScaleOffset;
    }
#pragma unroll
    for (unsigned ms = 0; ms < 2U; ++ms) {
#pragma unroll
        for (unsigned nt = 0; nt < 2U; ++nt) {
            const unsigned br = kBN + ms * kBMSub + wg * 16U + 8U * nt + g;
            b_off[ms][nt] = br * kRowBytes + 4U * t;
            sb_off[ms][nt] = br * kRowBytes + kScaleOffset;
        }
    }

    constexpr unsigned kNumStages = ffn / kBK;
    float acc0[4][2][4]{}, acc1[4][2][4]{};
    load(0U, 0U);
    cp_async_commit();
    for (unsigned s = 0; s < kNumStages; ++s) {
        cp_async_wait<0>();
        __syncthreads();
        if (s + 1U < kNumStages) { load(s + 1U, (s + 1U) & 1U); cp_async_commit(); }
        if (live_n0 == 0U && live_n1 == 0U) continue;
        const std::uint8_t* st = smem + (s & 1U) * kStageBytes;
        unsigned sa_w[4], sb_w0[2], sb_w1[2];
#pragma unroll
        for (unsigned mt = 0; mt < 4U; ++mt) sa_w[mt] = *reinterpret_cast<const unsigned*>(st + sa_off[mt]);
#pragma unroll
        for (unsigned nt = 0; nt < 2U; ++nt) {
            if (nt < live_n0) sb_w0[nt] = *reinterpret_cast<const unsigned*>(st + sb_off[0][nt]);
            if (nt < live_n1) sb_w1[nt] = *reinterpret_cast<const unsigned*>(st + sb_off[1][nt]);
        }
#pragma unroll
        for (unsigned kb = 0; kb < kBlocksPerStage; ++kb) {
            unsigned af[4][4];
#pragma unroll
            for (unsigned mt = 0; mt < 4U; ++mt) {
                const std::uint8_t* p = st + a_off[mt] + 32U * kb;
                af[mt][0] = *reinterpret_cast<const unsigned*>(p);
                af[mt][1] = *reinterpret_cast<const unsigned*>(p + 8U * kRowBytes);
                af[mt][2] = *reinterpret_cast<const unsigned*>(p + 16U);
                af[mt][3] = *reinterpret_cast<const unsigned*>(p + 8U * kRowBytes + 16U);
            }
#pragma unroll
            for (unsigned nt = 0; nt < 2U; ++nt) {
                if (nt < live_n0) {
                    const std::uint8_t* p = st + b_off[0][nt] + 32U * kb;
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(p);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(p + 16U);
                    const unsigned sb = sb_w0[nt] >> (8U * kb);
#pragma unroll
                    for (unsigned mt = 0; mt < 4U; ++mt)
                        mma_mxfp8(acc0[mt][nt], af[mt], b0, b1, sa_w[mt] >> (8U * kb), sb);
                }
                if (has_sub1 && nt < live_n1) {
                    const std::uint8_t* p = st + b_off[1][nt] + 32U * kb;
                    const unsigned b0 = *reinterpret_cast<const unsigned*>(p);
                    const unsigned b1 = *reinterpret_cast<const unsigned*>(p + 16U);
                    const unsigned sb = sb_w1[nt] >> (8U * kb);
#pragma unroll
                    for (unsigned mt = 0; mt < 4U; ++mt)
                        mma_mxfp8(acc1[mt][nt], af[mt], b0, b1, sa_w[mt] >> (8U * kb), sb);
                }
            }
        }
    }
    cp_async_wait<0>();

    const unsigned col0 = out0 + wc * 64U;
    const auto store_sub = [&](const float (&acc)[4][2][4], unsigned rbase, unsigned live_n) {
        if (live_n == 0U) return;
#pragma unroll
        for (unsigned nt = 0; nt < 2U; ++nt) {
            if (nt >= live_n) continue;
#pragma unroll
            for (unsigned z = 0; z < 4U; ++z) {
                const unsigned local_r = rbase + 8U * nt + 2U * t + (z & 1U);
                if (local_r >= count) continue;
                const unsigned orig_r = csr.rows[begin + local_r];
                const unsigned slot = csr.slots[begin + local_r];
                const float rw = at(v.route_weights, orig_r)[slot];
                float* dst = at(v.accumulation, orig_r) + col0 + (z >> 1U) * 8U + g;
#pragma unroll
                for (unsigned mt = 0; mt < 4U; ++mt) {
                    red_add_f32(dst + mt * 16U, acc[mt][nt][z] * rw);
                }
            }
        }
    };
    store_sub(acc0, row_base0, live_n0);
    if (has_sub1) store_sub(acc1, row_base1, live_n1);
}

bool try_enqueue(const Rows& v, std::uint32_t rows, std::uint32_t clear_words, const Weights& w,
                 std::uint32_t* record, cudaStream_t s, const moe_slot_merge::CommitInjection* injection) {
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
             std::uint32_t* record, cudaStream_t s, bool moe_mma, const moe_slot_merge::CommitInjection* injection) {
    validate_expert_arithmetic(w,moe_mma);
    validate_route_storage(v, rows);
#if !defined(__HIPCC__)
    if (moe_mxfp8::try_enqueue(v, rows, clear_words, w, record, s, injection)) return moe_mma;
#endif
    if (v.route_bf16 && (native_types(w) || w.arithmetic==ExpertArithmetic::gsq_a8_dot4))
        qwen_route::require_composition(true, qwen_route::Composition::other_weight_pack);
    enqueue_prologue(v, rows, clear_words, s);
    const bool dispatched = enqueue_routed(v, rows, w, tables, s, moe_mma);
    enqueue_merge(v, rows, s);
    enqueue_commit(v, rows, record, s, injection);
    return dispatched;
}

}  // namespace strix::cuda::qwen_moe
