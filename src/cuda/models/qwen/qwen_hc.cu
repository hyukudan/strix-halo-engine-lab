// CUDA Qwen prefill, family "hc": hyper-connection mixes, elementwise steps, MoE router and LM head, bit-identical to the
// HIP A8-profile tiled prefill on gfx1151 (engine bf60d9d2). See include/strix/cuda/qwen_hc.hpp for the API.
//
// Every floating-point operation below is one explicit IEEE operation (__fmaf_rn / __fadd_rn / __fmul_rn / __fdiv_rn)
// mirroring the HIP instruction, as read in the gfx1151 ISA (disassembly of each translation unit; ISA line numbers are
// relative to the kernel symbol's label line):
//   [N] rows_prepare_hyper_norm_kernel<u16,HyperTileRows> (hip_hyper_mix_launcher.s:398955): `sum += v*v` is
//       v_dual_fmac_f32 v3, v5, v5 (+66); LDS tree v_add_f32 strides 128..1 (+86..+185); `red/2560` is the
//       v_div_scale/fmas/fixup sequence (correctly rounded, +199..+216); `+ eps` v_add_f32 (+217); rsqrtf = the
//       2^24 / v_rsq_f32 / 2^12 sequence (+219..+226, amd_rsqrtf); `x*inverse*w` two v_mul_f32 (+257, +259).
//   [P] wide2_splitk_hyper_projection_kernel<8,true,false> (hip_hyper_mix_launcher.s:312631): chains are the
//       generated v_dual_fmac_f32 of hip_hc_wide2_vopd.inc (fma(x, c, acc), j = 0..3 per 128-feature chunk); fold =
//       DPP row_xmask 1/2/4/8 + v_permlanex16 then v_add_f32 (+822..+1025); epilogue: total/streams correctly rounded
//       (+1124..+1139, +2540..+2547), expf(-scaled) as amd_expf with negated constants (+2548..+2560), 1 + e
//       (v_add_f32), 1/(1+e) correctly rounded (+2561..+2574), low = scaled * sig v_mul_f32 (+2576), injection =
//       sig + sig v_add_f32 (+1177).
//   [O] wide2_hyper_output_kernel<u16,32,true,false> (hip_hyper_mix_launcher.s:340714): gate chains = the generated
//       v_dual_fmac_f32 of hip_hc_wide2_output_vopd.inc (fma(low, c, g), k ascending); the stream mix is CONTRACTED:
//       v_fma_f32 v3, n0, sig0, 0 then v_fmac_f32 for s = 1, 2, 3 (+838..+848); `/4` is v_mul_f32 0x3e800000 (+849);
//       BF16 RNE v_bfe/v_add3 (+851..+853).
//   [E] embedding_kernel<u16,q8_0> (hip_embedding_launcher.s:3165): v_fma_mix_f32 scale, code, -0 = the exact product.
//   [I] inject_rows_kernel<u16,ElementwiseTileRowsArgs> (hip_runtime_launchers.s:2602) and inject_kernel<u16> (:1560):
//       CONTRACTED, v_fmac_f32 hyper, weight, hidden. [C] combine_rows_kernel<u16,TileRows> (:3235): v_add_f32.
//   [S] rows_moe_route_select_kernel<wave,RouterTileRowsArgs> (hip_moe_route_launcher.s:107647): v_max_f32 (+86..+138),
//       expf(l - max) = amd_expf (+159..+175), adds (+178, +220), correctly rounded division (+236..+252), compare/
//       select top-k with ds_bpermute xor butterflies (+697..).
//   [L] prefetch8_wave_q8_lm_head_kernel<u16,8> (hip_lm_head_launcher.s:180867): coefficient = v_fma_mix_f32 scale,
//       code, -0 (exact product, +103..+123), leaf chain CONTRACTED v_fmac_f32 partial, coef, x (+114..+129),
//       __shfl_down tree adds (+146..).
#include "../../weight/arch/sm120_sources.cuh"
#include "strix/env_flags.hpp"
#include "qwen_turbo_mode.hpp"
#include "strix/lever.hpp"
#include "strix/cuda/core/decode_rows.hpp"
#include "strix/cuda/qwen_hc.hpp"
#include "strix/cuda/qwen_hc_exact_shape.hpp"
#include "strix/cuda/amd_math.cuh"
#include "../../core/lookup_cuda.cuh"
#include "../../core/mma_tile.cuh"
#include "../../core/route_softmax.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <unordered_map>
#if defined(STRIX_QWEN_CUDA_HAS_CUBLASLT) && !defined(__HIPCC__)
#include "strix/core/strided_batched_gemm.hpp"
#include <cublasLt.h>
#include <cuda_bf16.h>
#endif

namespace strix::cuda::qwen_hc {
namespace {

namespace am = strix::cuda::amdmath;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("qwen_hc ") + what + ": " + cudaGetErrorString(e));
}

// STRIX_QRTX_HC_COMPACT_NORM=0: the HC mix stores and re-reads the full FP32 normalized rows (40 KB per row). Bitwise
// (exact and FAST tiled paths): the projection and output kernels rebuild each normalized value from the BF16 input and
// the stored per-(row, stream) inverse with the norm kernel's own two roundings.
inline constexpr strix::lever::Decl hc_compact_norm_lever{
    .name = "qwen_hc_compact_norm", .env = "STRIX_QRTX_HC_COMPACT_NORM", .exactness = strix::lever::Exactness::bitwise,
    .default_on = true, .source = "scripts/bench/cuda/qwen_fast/ident.sh: exact and FAST logit dumps byte-identical on/off"};
bool hc_compact_norm_enabled() {
    static const bool on = strix::lever::select(hc_compact_norm_lever, {}).on;
    return on;
}
// STRIX_QRTX_HC_EXACT_FULL=0: exact automatic calls above the rows-form cap use the compact layout again (the admission before
// this lever). Bitwise: layout only (hc_compact_workspace in qwen_hc.hpp).
inline constexpr strix::lever::Decl hc_exact_full_lever{
    .name = "qwen_hc_exact_full_workspace", .env = "STRIX_QRTX_HC_EXACT_FULL", .exactness = strix::lever::Exactness::bitwise,
    .default_on = true, .source = "wave4 rtx_integ t1b hc fixture, sm_120 8076 rows: full mix 4.045 ms vs compact 4.227, hashes equal"};
bool hc_exact_full_enabled() {
    static const bool on = strix::lever::select(hc_exact_full_lever, {}).on;
    return on;
}
// STRIX_QRTX_HC_INJECT_VEC=0: the scalar inject kernel (one element per thread). Bitwise.
inline constexpr strix::lever::Decl hc_inject_vec_lever{
    .name = "qwen_hc_inject_vec", .env = "STRIX_QRTX_HC_INJECT_VEC", .exactness = strix::lever::Exactness::bitwise,
    .default_on = true, .source = "scripts/bench/cuda/qwen_fast/ident.sh: exact and FAST logit dumps byte-identical on/off"};
bool hc_inject_vec_enabled() {
    static const bool on = strix::lever::select(hc_inject_vec_lever, {}).on;
    return on;
}
// STRIX_QRTX_HC_OUTPUT_BATCHED=0: the fused exact output epilogue computes its sigmoids one at a time again (each one's two
// table gathers consumed by branches before the next starts). Bitwise: amd_expf_batch = amd_expf per element (same operations).
inline constexpr strix::lever::Decl hc_output_batched_lever{
    .name = "qwen_hc_output_batched_sigmoid", .env = "STRIX_QRTX_HC_OUTPUT_BATCHED", .exactness = strix::lever::Exactness::bitwise,
    .default_on = true, .source = "wave4/next1112/rtx_hc3-REPORT.md: hc3 fixture hashes equal, exhaustive 2^32 sigmoid batch check"};
bool hc_output_batched_enabled() {
    static const bool on = strix::lever::select(hc_output_batched_lever, {}).on;
    return on;
}

__device__ __forceinline__ float bf16_to_float(std::uint16_t v) { return __uint_as_float(static_cast<std::uint32_t>(v) << 16U); }
// HIP store_activation (hip_hyper_mix_launcher.hip:202-214, hip_runtime_launchers.hip:118-128): RNE, no NaN case.
// NaN: gfx1151 arithmetic writes the canonical 0x7fc00000 for a generated NaN (-> BF16 0x7fc0), CUDA writes 0x7fffffff,
// which the rounding trick would wrap to 0x8000 (-0, a silently lost NaN). So a NaN is stored as HIP's canonical NaN
// (payloads of propagated input NaNs are not reproduced; plan rules 3-4).
__device__ __forceinline__ std::uint16_t float_to_bf16(float v) {
    if (v != v) return 0x7fc0U;
    const std::uint32_t b = __float_as_uint(v);
    return static_cast<std::uint16_t>((b + 0x7fffU + ((b >> 16U) & 1U)) >> 16U);
}
__device__ __forceinline__ float half_bits_to_float(std::uint16_t h) { return weight::Q8Block::scale_bits(h); }
// sigmoid(x) = 1.0F / (1.0F + expf(-x)) (hip_hyper_mix_launcher.hip:399-404; ISA [P], [O]).
__device__ __forceinline__ float amd_sigmoid(const am::Tables& t, float x) {
    return __fdiv_rn(1.0F, __fadd_rn(1.0F, am::amd_expf(t, -x)));
}
// amd_sigmoid of N independent values (bits of amd_sigmoid per element; table gathers batched: amd_math.cuh amd_expf_batch).
template <unsigned N>
__device__ __forceinline__ void amd_sigmoid_batch(const am::Tables& t, const float (&x)[N], float (&y)[N]) {
    float m[N];
#pragma unroll
    for (unsigned i = 0; i < N; ++i) m[i] = -x[i];
    am::amd_expf_batch<N>(t, m, y);
#pragma unroll
    for (unsigned i = 0; i < N; ++i) y[i] = __fdiv_rn(1.0F, __fadd_rn(1.0F, y[i]));
}

// Only HC streams and the router input widen. Dense sublayer activations retain their BF16 storage.
__device__ __forceinline__ float activation_value(std::uint16_t v) { return bf16_to_float(v); }
__device__ __forceinline__ float activation_value(float v) { return v; }

template <class Stream>
__device__ __forceinline__ Stream stream_value(float v) {
    if constexpr (std::is_same_v<Stream, float>) return v;
    else return float_to_bf16(v);
}

#include "cuda/core/hc_wide_low_rank_body.inc"

// ---------------------------------------------------------------------------------------------------------------------
#include "../../core/hc_elementwise_body.inc"

#include "cuda/core/route_logits_fma_body.inc"

#include "cuda/core/hc_wide_low_rank_register_body.inc"

#include "cuda/core/dense/lm_head_q8_fma_body.inc"

}  // namespace

std::size_t hc_packed_bytes() noexcept { return kDownCodeBytes + kDownScaleBytes + kUpCodeBytes + kUpScaleBytes; }
HcPacked hc_packed_view(void* base) noexcept {
    auto* b = static_cast<unsigned char*>(base);
    HcPacked p;
    p.down_codes = reinterpret_cast<std::int8_t*>(b);
    p.down_scales = reinterpret_cast<float*>(b + kDownCodeBytes);
    p.up_codes = reinterpret_cast<std::uint32_t*>(b + kDownCodeBytes + kDownScaleBytes);
    p.up_scales = reinterpret_cast<float*>(b + kDownCodeBytes + kDownScaleBytes + kUpCodeBytes);
    return p;
}
void hc_pack(const void* down_q8, const void* up_q8, const HcPacked& packed, cudaStream_t stream) {
    const unsigned items = kRank * (kWide / 32U) + kWide * (kRank / 32U);
    hc_pack_kernel<<<blocks_for(items, 256U), 256U, 0, stream>>>(static_cast<const unsigned char*>(down_q8),
        static_cast<const unsigned char*>(up_q8), packed);
    check(cudaGetLastError(), "pack launch");
}

namespace {
bool hc_rows_split_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_HC_ROWS_SPLIT", true);
    return on;
}
bool hc_out_reg_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_HC_OUT_REG", true);
    return on;
}
// Opt-in (default off until live RTX parity/perf gate): compact norm on decode rows forms (bit-identical; skips the
// 40 KB/row FP32 normalized write/read) and wider row reuse (halves down/up weight re-reads for 4..16-row windows).
bool hc_rows_compact_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_HC_ROWS_COMPACT", false);
    return on;
}
bool hc_rows_wide_reuse_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_HC_ROWS_WIDE", false);
    return on;
}
template <unsigned R, unsigned OG, unsigned RG, unsigned RO, bool Compact>
void hc_mix_rows_g(const HcMixArgs& a, const am::Tables& tables, cudaStream_t stream, bool split) {
    hc_projection_rows_kernel<R, OG, RG, Compact><<<dim3(kRank / OG + (a.inject ? 1U : 0U), (R + RG - 1U) / RG), 512U, 0, stream>>>(
        a.normalized, a.packed.down_codes, a.packed.down_scales, a.inject, a.normalized, a.injection, tables, a.input, a.norm);
    check(cudaGetLastError(), "projection rows launch");
    if constexpr (Compact) {
        hc_output_rows_reg_kernel<R, RO, 16U, true><<<dim3(kHidden / 16U, (R + RO - 1U) / RO), 64U, 0, stream>>>(a.normalized,
            a.packed.up_codes, a.packed.up_scales, a.output, tables, a.input, a.norm);
    } else if (hc_out_reg_enabled() && split) {  // legacy seam (HC_ROWS_SPLIT=0) keeps the old kernel
        hc_output_rows_reg_kernel<R, RO, 16U, false><<<dim3(kHidden / 16U, (R + RO - 1U) / RO), 64U, 0, stream>>>(a.normalized,
            a.packed.up_codes, a.packed.up_scales, a.output, tables);
    } else {
        hc_output_rows_kernel<R, RO><<<dim3(kHidden / 32U, (R + RO - 1U) / RO), 128U, 0, stream>>>(a.normalized, a.packed.up_codes,
            a.packed.up_scales, a.output, tables);
    }
    check(cudaGetLastError(), "output rows launch");
}
template <unsigned R, bool Compact> void hc_mix_rows_r(const HcMixArgs& a, const am::Tables& tables, cudaStream_t stream) {
    constexpr unsigned OG = R >= 8U ? 8U : R >= 4U ? 4U : R >= 2U ? 2U : 1U, RG = R >= 8U ? 2U : 1U, RO = R >= 4U ? 2U : 1U;
    if (!hc_rows_split_enabled()) {
        hc_mix_rows_g<R, 1U, R, R, Compact>(a, tables, stream, false);
    } else if (hc_rows_wide_reuse_enabled()) {
        constexpr unsigned WOG = R >= 4U ? 4U : OG;
        constexpr unsigned WRG = R >= 8U ? 4U : 1U;
        constexpr unsigned WRO = R >= 4U ? 4U : 1U;
        hc_mix_rows_g<R, WOG, WRG, WRO, Compact>(a, tables, stream, true);
    } else {
        hc_mix_rows_g<R, OG, RG, RO, Compact>(a, tables, stream, true);
    }
}
template <unsigned R, bool Compact> void hc_mix_rows_hi(const HcMixArgs& a, const am::Tables& tables, cudaStream_t stream) {
    if (hc_rows_wide_reuse_enabled()) hc_mix_rows_g<R, 4U, 4U, 4U, Compact>(a, tables, stream, true);
    else hc_mix_rows_g<R, 8U, 2U, 2U, Compact>(a, tables, stream, true);
}
template <bool Compact> void hc_mix_rows(const HcMixArgs& a, const am::Tables& tables, cudaStream_t stream) {
    switch (a.rows) {
    case 1: hc_mix_rows_r<1, Compact>(a, tables, stream); break;
    case 2: hc_mix_rows_r<2, Compact>(a, tables, stream); break;
    case 3: hc_mix_rows_r<3, Compact>(a, tables, stream); break;
    case 4: hc_mix_rows_r<4, Compact>(a, tables, stream); break;
    case 5: hc_mix_rows_r<5, Compact>(a, tables, stream); break;
    case 6: hc_mix_rows_r<6, Compact>(a, tables, stream); break;
    case 7: hc_mix_rows_r<7, Compact>(a, tables, stream); break;
    case 8: hc_mix_rows_r<8, Compact>(a, tables, stream); break;
    // 9..16 rows (core::decode_rows_max, split forms only): R is only the row bound of the row groups, so each row's
    // chains are the R = 8 ones
    case 9: hc_mix_rows_hi<9, Compact>(a, tables, stream); break;
    case 10: hc_mix_rows_hi<10, Compact>(a, tables, stream); break;
    case 11: hc_mix_rows_hi<11, Compact>(a, tables, stream); break;
    case 12: hc_mix_rows_hi<12, Compact>(a, tables, stream); break;
    case 13: hc_mix_rows_hi<13, Compact>(a, tables, stream); break;
    case 14: hc_mix_rows_hi<14, Compact>(a, tables, stream); break;
    case 15: hc_mix_rows_hi<15, Compact>(a, tables, stream); break;
    default: hc_mix_rows_hi<16, Compact>(a, tables, stream); break;
    }
}
bool route_split_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_ROUTE_SPLIT", true);
    return on;
}
template <unsigned R, bool SPLIT> void route_rows_rs(const std::uint16_t* hidden, const float* w, float* logits, cudaStream_t stream) {
    constexpr unsigned smem = kRtePerBlock * kRtePitch * 4U + R * (SPLIT ? kHidden + 2U : kHidden) * 2U;
    static const cudaError_t attr =
        cudaFuncSetAttribute(route_logits_rows_kernel<R, SPLIT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    check(attr, "route logits rows smem");
    static const bool pipe = strix::envcfg::flag("STRIX_QRTX_ROUTE_PIPE", true);
    if (SPLIT && pipe && (reinterpret_cast<std::uintptr_t>(hidden) & 15U) == 0U && (reinterpret_cast<std::uintptr_t>(w) & 15U) == 0U) {
        constexpr unsigned psmem = kRtePerBlock * kRtvWP * 4U + R * kRtvXP * 2U;
        static const cudaError_t pattr =
            cudaFuncSetAttribute(route_logits_pipe_kernel<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, psmem);
        check(pattr, "route logits pipe smem");
        route_logits_pipe_kernel<R><<<kExperts / kRtePerBlock, 128U, psmem, stream>>>(hidden, w, logits);
        return;
    }
    route_logits_rows_kernel<R, SPLIT><<<kExperts / kRtePerBlock, 256U, smem, stream>>>(hidden, w, logits);
}
template <unsigned R> void route_rows_r(const std::uint16_t* hidden, const float* w, float* logits, cudaStream_t stream) {
    if (route_split_enabled()) route_rows_rs<R, true>(hidden, w, logits, stream);
    else route_rows_rs<R, false>(hidden, w, logits, stream);
}
}  // namespace

#if defined(STRIX_QWEN_CUDA_HAS_CUBLASLT) && !defined(__HIPCC__)
namespace hc_lt {
constexpr unsigned kChunk = 2048U;
constexpr unsigned kDownN = kRank + 8U;  // kRank low outputs + kStreams inject outputs + pad to multiple of 8

bool enabled() {
    static int env = -2;
    return qwen_turbo_mode::flag_or_turbo("STRIX_QRTX_HC_LT", env);
}

inline void check_lt(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("qwen_hc hc_lt: ") + what + " status " + std::to_string(static_cast<int>(s)));
}

__device__ __forceinline__ float lt_sigmoid(float x) {
    return 1.0F / (1.0F + __expf(-x));
}

#include "../../core/hc_lt_kernels_body.inc"

bool route_fast_enabled() {
    static int env = -2;
    return qwen_turbo_mode::flag_or_turbo("STRIX_QRTX_ROUTE_FAST", env);
}

struct Plan {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t wa{}, xb{}, yd{};
    cublasLtMatmulHeuristicResult_t algo{};
    bool valid = false;
    void destroy() {
        if (yd) cublasLtMatrixLayoutDestroy(yd);
        if (xb) cublasLtMatrixLayoutDestroy(xb);
        if (wa) cublasLtMatrixLayoutDestroy(wa);
        if (op) cublasLtMatmulDescDestroy(op);
        op = nullptr; wa = xb = yd = nullptr; valid = false;
    }
    void init(cublasLtHandle_t h, unsigned m, unsigned n, unsigned k, cudaDataType_t out_type, void* ws, std::size_t ws_bytes,
              cudaStream_t stream) {
        destroy();
        check_lt(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
        const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        check_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "ta");
        check_lt(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "tb");
        check_lt(cublasLtMatrixLayoutCreate(&wa, CUDA_R_16BF, k, n, k), "wa");
        check_lt(cublasLtMatrixLayoutCreate(&xb, CUDA_R_16BF, k, m, k), "xb");
        check_lt(cublasLtMatrixLayoutCreate(&yd, out_type, n, m, n), "yd");
        cublasLtMatmulPreference_t pref{};
        check_lt(cublasLtMatmulPreferenceCreate(&pref), "pref");
        check_lt(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)), "ws");
        int found = 0;
        constexpr int kMaxCand = 16;
        cublasLtMatmulHeuristicResult_t cands[kMaxCand]{};
        check_lt(cublasLtMatmulAlgoGetHeuristic(h, op, wa, xb, yd, yd, pref, kMaxCand, cands, &found), "heur");
        cublasLtMatmulPreferenceDestroy(pref);
        // A wider route shape is optional. Cache a miss and retry with chunk plans.
        if (!found && m > kChunk) {
            destroy();
            return;
        }
        if (!found) throw std::runtime_error("qwen_hc hc_lt: no cuBLASLt algo found");
        algo = cands[0];
        // Autotune top-16 candidates ONCE per full chunk shape using scratch buffers (with VRAM headroom guard);
        // tail shapes use the top heuristic directly to avoid first-hit host-sync latency spikes.
        if (found > 1 && m >= kChunk) {
            const std::size_t bw = std::size_t{n} * k * sizeof(__nv_bfloat16);
            const std::size_t bx = std::size_t{k} * m * sizeof(__nv_bfloat16);
            const std::size_t by = std::size_t{n} * m * (out_type == CUDA_R_32F ? 4ULL : 2ULL);
            std::size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > bw + bx + by + (1ULL << 30U)) {
                void *tw = nullptr, *tx = nullptr, *ty = nullptr;
                if (cudaMalloc(&tw, bw) == cudaSuccess && cudaMalloc(&tx, bx) == cudaSuccess && cudaMalloc(&ty, by) == cudaSuccess) {
                    cudaMemsetAsync(tw, 0, bw, stream); cudaMemsetAsync(tx, 0, bx, stream); cudaMemsetAsync(ty, 0, by, stream);
                    cudaEvent_t e0 = nullptr, e1 = nullptr;
                    cudaEventCreate(&e0); cudaEventCreate(&e1);
                    const float alpha = 1.0F, beta = 0.0F;
                    float best_ms = 1e30F;
                    for (int i = 0; i < found; ++i) {
                        if (cublasLtMatmul(h, op, &alpha, tw, wa, tx, xb, &beta, ty, yd, ty, yd, &cands[i].algo, ws, ws_bytes, stream) != CUBLAS_STATUS_SUCCESS)
                            continue;
                        cudaEventRecord(e0, stream);
                        if (cublasLtMatmul(h, op, &alpha, tw, wa, tx, xb, &beta, ty, yd, ty, yd, &cands[i].algo, ws, ws_bytes, stream) != CUBLAS_STATUS_SUCCESS)
                            continue;
                        cudaEventRecord(e1, stream);
                        cudaEventSynchronize(e1);
                        float dt = 1e30F;
                        cudaEventElapsedTime(&dt, e0, e1);
                        if (dt < best_ms) { best_ms = dt; algo = cands[i]; }
                    }
                    cudaEventDestroy(e0); cudaEventDestroy(e1);
                }
                if (tw) cudaFree(tw);
                if (tx) cudaFree(tx);
                if (ty) cudaFree(ty);
            }
        }
        valid = true;
    }
    void run(cublasLtHandle_t h, const void* w, const void* x, void* y, void* ws, std::size_t ws_bytes, cudaStream_t stream) const {
        const float alpha = 1.0F, beta = 0.0F;
        check_lt(cublasLtMatmul(h, op, &alpha, w, wa, x, xb, &beta, y, yd, y, yd, &algo.algo, ws, ws_bytes, stream), "matmul");
    }
};

struct WeightKey {
    const void* dc;
    const void* inj;
    const void* uc;
    bool operator==(const WeightKey& o) const { return dc == o.dc && inj == o.inj && uc == o.uc; }
};
struct WeightKeyHash {
    std::size_t operator()(const WeightKey& k) const {
        return reinterpret_cast<std::uintptr_t>(k.dc) ^ (reinterpret_cast<std::uintptr_t>(k.inj) * 0x9e3779b97f4a7c15ULL) ^
               (reinterpret_cast<std::uintptr_t>(k.uc) << 1U);
    }
};
struct CachedWeights {
    __nv_bfloat16* w_down = nullptr;
    __nv_bfloat16* w_up = nullptr;
};

struct PlanPair {
    Plan down{}, up{};
};

struct State {
    cublasLtHandle_t handle{};
    void* ws = nullptr;
    std::size_t ws_bytes = 32ULL << 20;
    __nv_bfloat16* x_bf16 = nullptr;
    float* low_pre = nullptr;
    __nv_bfloat16* low_bf16 = nullptr;
    __nv_bfloat16* gates_bf16 = nullptr;
    std::unordered_map<WeightKey, CachedWeights, WeightKeyHash> wcache;
    std::unordered_map<unsigned, std::unique_ptr<PlanPair>> plans;
    std::unordered_map<const float*, __nv_bfloat16*> route_wcache;
    std::unordered_map<unsigned, std::unique_ptr<Plan>> route_plans;
    void ensure() {
        if (handle) return;
        check_lt(cublasLtCreate(&handle), "create");
        check(cudaMalloc(&ws, ws_bytes), "hc_lt ws");
        check(cudaMalloc(&x_bf16, std::size_t{kChunk} * kWide * sizeof(__nv_bfloat16)), "hc_lt x");
        check(cudaMalloc(&low_pre, std::size_t{kChunk} * kDownN * sizeof(float)), "hc_lt lp");
        check(cudaMalloc(&low_bf16, std::size_t{kChunk} * kRank * sizeof(__nv_bfloat16)), "hc_lt lb");
        check(cudaMalloc(&gates_bf16, std::size_t{kChunk} * kWide * sizeof(__nv_bfloat16)), "hc_lt g");
    }
    const CachedWeights& get_weights(const HcMixArgs& a, cudaStream_t stream) {
        const WeightKey key{a.packed.down_codes, a.inject, a.packed.up_codes};
        if (auto it = wcache.find(key); it != wcache.end()) return it->second;
        CachedWeights cw;
        check(cudaMalloc(&cw.w_down, std::size_t{kDownN} * kWide * sizeof(__nv_bfloat16)), "hc_lt wd");
        check(cudaMalloc(&cw.w_up, std::size_t{kWide} * kRank * sizeof(__nv_bfloat16)), "hc_lt wu");
        constexpr std::size_t kDownGroups = std::size_t{kDownN} * (kWide / 32U);
        dequant_down_bf16_kernel<<<blocks_for(kDownGroups, 256U), 256U, 0, stream>>>(
            a.packed.down_codes, a.packed.down_scales, a.inject, cw.w_down);
        constexpr std::size_t kUpQuads = std::size_t{kRank / 4U} * kWide;
        dequant_up_bf16_kernel<<<blocks_for(kUpQuads, 256U), 256U, 0, stream>>>(
            a.packed.up_codes, a.packed.up_scales, cw.w_up);
        return wcache.emplace(key, cw).first->second;
    }
    const PlanPair& get_plans(unsigned m, cudaStream_t stream) {
        auto it = plans.find(m);
        if (it != plans.end()) return *it->second;
        auto pp = std::make_unique<PlanPair>();
        pp->down.init(handle, m, kDownN, kWide, CUDA_R_32F, ws, ws_bytes, stream);
        pp->up.init(handle, m, kWide, kRank, CUDA_R_16BF, ws, ws_bytes, stream);
        return *plans.emplace(m, std::move(pp)).first->second;
    }
    const __nv_bfloat16* get_route_w(const float* gate_inp, cudaStream_t stream) {
        if (auto it = route_wcache.find(gate_inp); it != route_wcache.end()) return it->second;
        __nv_bfloat16* w = nullptr;
        const std::size_t elems = std::size_t{kExperts} * kHidden;
        check(cudaMalloc(&w, elems * sizeof(__nv_bfloat16)), "hc_lt route w");
        f32_to_bf16_vec_kernel<<<blocks_for(elems / 4ULL, 256U), 256U, 0, stream>>>(gate_inp, w, elems / 4ULL);
        return route_wcache.emplace(gate_inp, w).first->second;
    }
    const Plan& get_route_plan(unsigned m, cudaStream_t stream) {
        if (auto it = route_plans.find(m); it != route_plans.end()) return *it->second;
        auto p = std::make_unique<Plan>();
        p->init(handle, m, kExperts, kHidden, CUDA_R_32F, ws, ws_bytes, stream);
        return *route_plans.emplace(m, std::move(p)).first->second;
    }
};

State& state() {
    static State s;
    return s;
}

void run(const HcMixArgs& a, cudaStream_t stream) {
    auto& s = state();
    s.ensure();
    const CachedWeights& cw = s.get_weights(a, stream);
    for (unsigned r0 = 0; r0 < a.rows; r0 += kChunk) {
        const unsigned m = std::min(kChunk, a.rows - r0);
        const PlanPair& pp = s.get_plans(m, stream);
        norm_to_bf16_kernel<<<dim3(m, kStreams), 256U, 0, stream>>>(
            a.input + std::size_t{r0} * kWide, a.norm, a.epsilon, s.x_bf16, m);
        pp.down.run(s.handle, cw.w_down, s.x_bf16, s.low_pre, s.ws, s.ws_bytes, stream);
        low_epilogue_kernel<<<blocks_for(std::size_t{m} * kDownN, 256U), 256U, 0, stream>>>(
            s.low_pre, s.low_bf16, a.inject && a.injection ? a.injection + std::size_t{r0} * kStreams : nullptr, m);
        pp.up.run(s.handle, cw.w_up, s.low_bf16, s.gates_bf16, s.ws, s.ws_bytes, stream);
        mix_epilogue_bf16_kernel<<<blocks_for(std::size_t{m} * (kHidden / 8U), 256U), 256U, 0, stream>>>(
            s.x_bf16, s.gates_bf16, a.output + std::size_t{r0} * kHidden, m);
    }
    check(cudaGetLastError(), "hc_lt launch");
}

bool try_route_logits(const std::uint16_t* hidden, const float* gate_inp, std::uint32_t rows, float* logits, cudaStream_t stream) {
    if (!route_fast_enabled() || rows < 256U || (kHidden & 7U) != 0U || (kExperts & 7U) != 0U) return false;
    auto& s = state();
    s.ensure();
    const __nv_bfloat16* w = s.get_route_w(gate_inp, stream);
    static const bool fold = strix::envcfg::flag("STRIX_QRTX_ROUTE_SBGEMM", false);
    unsigned r0 = 0;
    if (fold && rows >= 2U * kChunk) {
        // W is shared. X and logits are contiguous caller buffers, never HC chunk scratch.
        // Fold only full chunks so Lt tunes and caches one plan per full width.
        using Batch = strix::core::StridedBatchedGemmPlan;
        const Batch batch{kExperts, kChunk, kHidden, static_cast<int>(rows / kChunk),
                          kHidden, kHidden, kExperts, 0,
                          std::int64_t{kChunk} * kHidden, std::int64_t{kChunk} * kExperts};
        if (batch.classify(2, 4, 16) == Batch::Call::folded) {
            const bool ran = strix::core::bind_strided_batched_gemm(
                batch, w, reinterpret_cast<const __nv_bfloat16*>(hidden), logits, 16, true, false,
                [&](int width, auto weights, auto x, auto y) {
                    const Plan& p = s.get_route_plan(static_cast<unsigned>(width), stream);
                    if (!p.valid) return false;
                    p.run(s.handle, weights, x, y, s.ws, s.ws_bytes, stream);
                    return true;
                },
                [](const Batch&, auto, auto, auto) { return false; });
            if (ran) r0 = rows - rows % kChunk;
        }
    }
    for (; r0 < rows; r0 += kChunk) {
        const unsigned m = std::min(kChunk, rows - r0);
        const Plan& p = s.get_route_plan(m, stream);
        p.run(s.handle, w, hidden + std::size_t{r0} * kHidden, logits + std::size_t{r0} * kExperts, s.ws, s.ws_bytes, stream);
    }
    check(cudaGetLastError(), "hc_lt route_logits");
    return true;
}
}  // namespace hc_lt
#endif

void hc_mix(const HcMixArgs& a, const am::Tables& tables, cudaStream_t stream, unsigned stages) {
    if (!a.rows) return;
#if defined(STRIX_QWEN_CUDA_HAS_CUBLASLT) && !defined(__HIPCC__)
    if (a.mma && stages == 15U && !a.gates && a.rows >= 64U && hc_lt::enabled()) {
        hc_lt::run(a, stream);
        return;
    }
#endif
    if (a.rows > 65535U * kProjRows) throw std::invalid_argument("qwen_hc mix: too many rows");
    // rows_cap = the rows_form bound below: an exact automatic call that the rows forms can take is never made compact
    // unless opt-in STRIX_QRTX_HC_ROWS_COMPACT=1 is set.
    const unsigned rows_cap = hc_rows_split_enabled() ? core::decode_rows_max() : 8U;
    const bool rows_form = a.rows <= 8U || (a.rows <= core::decode_rows_max() && hc_rows_split_enabled());
    const bool rows_compact = rows_form && stages == 15U && !a.gates && !a.mma && decode_rows_enabled() &&
        hc_rows_compact_enabled() && hc_rows_split_enabled() && hc_out_reg_enabled() &&
        a.workspace_layout == HcWorkspaceLayout::automatic && a.input && a.norm &&
        (reinterpret_cast<std::uintptr_t>(a.input) & 7U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(a.norm) & 15U) == 0U;
    const bool compact = rows_compact || hc_compact_workspace(a, stages, hc_compact_norm_enabled(), decode_rows_enabled(),
        rows_cap, hc_exact_full_enabled());
    if ((stages & 1U) && compact) hc_norm_kernel<true><<<dim3(a.rows, kStreams), 256U, 0, stream>>>(a.input, a.norm, a.epsilon, a.normalized, tables);
    else if (stages & 1U) hc_norm_kernel<<<dim3(a.rows, kStreams), 256U, 0, stream>>>(a.input, a.norm, a.epsilon, a.normalized, tables);
    check(cudaGetLastError(), "norm launch");
    const unsigned out_blocks = kProjLowBlocks + (a.inject ? 1U : 0U);
    // Output blocks fastest (HIP default order): the 6 blocks of one row block run together and share its x rows in L2.
    if (a.mma) {  // FAST form: tensor-core projection + output (stages bit 1 / bit 2 as the exact path)
        static const bool attr = [] {
            check(cudaFuncSetAttribute(hc_output_mma_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kMmaOutSmem)), "mma attr");
            check(cudaFuncSetAttribute(hc_output_mma_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kMmaOutSmem)), "mma attr");
            return true;
        }();
        (void)attr;
        const unsigned row_tiles = (a.rows + kMmaOutRows - 1U) / kMmaOutRows;
        if (stages & 2U) projection_mma(a, tables, stream, compact);
        check(cudaGetLastError(), "mma projection launch");
        const dim3 og(row_tiles, kHidden / (32U * kMmaOutPasses));
        if ((stages & 4U) && compact) hc_output_mma_kernel<true><<<og, 128U, kMmaOutSmem, stream>>>(a.normalized,
            a.rows, a.packed.up_codes, a.packed.up_scales, a.output, a.gates, tables, a.input, a.norm);
        else if (stages & 4U) hc_output_mma_kernel<false><<<og, 128U, kMmaOutSmem, stream>>>(a.normalized,
            a.rows, a.packed.up_codes, a.packed.up_scales, a.output, a.gates, tables, a.input, a.norm);
        check(cudaGetLastError(), "mma output launch");
        if ((stages & 8U) && a.gates)
            hc_mix_epilogue_kernel<true><<<blocks_for(std::size_t{a.rows} * kHidden, 256U), 256U, 0, stream>>>(a.normalized, a.gates, a.rows,
                a.output, tables);
        return;
    }
    if ((!compact || rows_compact) && rows_form && stages == 15U && !a.gates && decode_rows_enabled()) {
        if (rows_compact) hc_mix_rows<true>(a, tables, stream);
        else hc_mix_rows<false>(a, tables, stream);
        return;
    }
    const dim3 proj_grid(out_blocks, (a.rows + kProjRows - 1U) / kProjRows);
    if ((stages & 2U) && compact) hc_projection_kernel<true><<<proj_grid, 256U, 0, stream>>>(a.normalized, a.rows,
        a.packed.down_codes, a.packed.down_scales, a.inject, a.normalized, a.injection, tables, a.input, a.norm);
    else if (stages & 2U) hc_projection_kernel<<<proj_grid, 256U, 0, stream>>>(a.normalized, a.rows,
        a.packed.down_codes, a.packed.down_scales, a.inject, a.normalized, a.injection, tables);
    check(cudaGetLastError(), "projection launch");
    const dim3 out_grid((a.rows + kOutRows - 1U) / kOutRows, kHidden / kOutThreads);
    const bool batched = hc_output_batched(a, hc_output_batched_enabled());
    if ((stages & 4U) && !a.gates && compact && batched)
        hc_output_kernel<true, true, true><<<out_grid, kOutThreads, 0, stream>>>(a.normalized, a.rows, a.packed.up_codes,
            a.packed.up_scales, a.output, nullptr, tables, a.input, a.norm);
    else if ((stages & 4U) && !a.gates && compact)
        hc_output_kernel<true, true><<<out_grid, kOutThreads, 0, stream>>>(a.normalized, a.rows, a.packed.up_codes, a.packed.up_scales,
            a.output, nullptr, tables, a.input, a.norm);
    else if ((stages & 4U) && !a.gates && batched)
        hc_output_kernel<true, false, true><<<out_grid, kOutThreads, 0, stream>>>(a.normalized, a.rows, a.packed.up_codes,
            a.packed.up_scales, a.output, nullptr, tables);
    else if ((stages & 4U) && !a.gates)
        hc_output_kernel<true><<<out_grid, kOutThreads, 0, stream>>>(a.normalized, a.rows, a.packed.up_codes, a.packed.up_scales,
            a.output, nullptr, tables);
    if ((stages & 4U) && a.gates)
        hc_output_kernel<false><<<out_grid, kOutThreads, 0, stream>>>(a.normalized, a.rows, a.packed.up_codes, a.packed.up_scales,
            a.output, a.gates, tables);
    if ((stages & 8U) && a.gates)
        hc_mix_epilogue_kernel<false><<<blocks_for(std::size_t{a.rows} * kHidden, 256U), 256U, 0, stream>>>(a.normalized, a.gates, a.rows,
            a.output, tables);
    check(cudaGetLastError(), "output launch");
}

void hc_mix_f32(const HcMixArgs& a, const float* input, float* router_input, const am::Tables& tables, cudaStream_t stream) {
    if (!a.rows) return;
    if (a.rows > 65535U * kProjRows) throw std::invalid_argument("qwen_hc mix: too many rows");
    const unsigned blocks = kProjLowBlocks + (a.inject ? 1U : 0U);
    hc_norm_kernel<false, float><<<dim3(a.rows, kStreams), 256U, 0, stream>>>(input, a.norm, a.epsilon, a.normalized, tables);
    check(cudaGetLastError(), "FP32 stream norm launch");
    hc_projection_kernel<<<dim3(blocks, (a.rows + kProjRows - 1U) / kProjRows), 256U, 0, stream>>>(a.normalized, a.rows,
        a.packed.down_codes, a.packed.down_scales, a.inject, a.normalized, a.injection, tables);
    check(cudaGetLastError(), "FP32 stream projection launch");
    const dim3 grid((a.rows + kOutRows - 1U) / kOutRows, kHidden / kOutThreads);
    if (router_input)
        hc_output_kernel<true, false, false, true><<<grid, kOutThreads, 0, stream>>>(a.normalized, a.rows,
            a.packed.up_codes, a.packed.up_scales, a.output, nullptr, tables, nullptr, nullptr, router_input);
    else
        hc_output_kernel<true><<<grid, kOutThreads, 0, stream>>>(a.normalized, a.rows,
            a.packed.up_codes, a.packed.up_scales, a.output, nullptr, tables);
    check(cudaGetLastError(), "FP32 stream output launch");
}

void token_embedding(const void* table, const std::uint32_t* ids, std::uint32_t rows, std::uint16_t* out, cudaStream_t stream) {
    if (!rows) return;
    const core::lookup::View view{{table, kVocab, kHidden}, core::lookup::Form::q8_0_to_bf16, out, rows};
    check(core::lookup::enqueue(view, core::lookup::TokenIds{ids}, stream), "embedding launch");
}
void hyper_expand(const std::uint16_t* in, std::uint32_t rows, std::uint16_t* out, cudaStream_t stream) {
    const std::size_t total = std::size_t{rows} * kWide;
    if (!total) return;
    expand_kernel<<<blocks_for(total, 256U), 256U, 0, stream>>>(in, out, total);
    check(cudaGetLastError(), "expand launch");
}
void hyper_expand(const std::uint16_t* in, std::uint32_t rows, float* out, cudaStream_t stream) {
    const std::size_t total = std::size_t{rows} * kWide;
    if (!total) return;
    expand_kernel<<<blocks_for(total, 256U), 256U, 0, stream>>>(in, out, total);
    check(cudaGetLastError(), "FP32 stream expand launch");
}
void inject(const std::uint16_t* hyper, const std::uint16_t* hidden, const float* injection, std::uint32_t rows,
    std::uint16_t* out, cudaStream_t stream) {
    const std::size_t total = std::size_t{rows} * kWide;
    if (!total) return;
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(hyper) | reinterpret_cast<std::uintptr_t>(hidden) |
                           reinterpret_cast<std::uintptr_t>(out)) & 15U) == 0U;
    if (aligned && rows <= 65535U && hc_inject_vec_enabled())
        inject_vec_kernel<<<dim3((kWide / 8U + 255U) / 256U, rows), 256U, 0, stream>>>(hyper, hidden, injection, out);
    else
        inject_kernel<<<blocks_for(total, 256U), 256U, 0, stream>>>(hyper, hidden, injection, out, total);
    check(cudaGetLastError(), "inject launch");
}
void inject(const float* hyper, const std::uint16_t* hidden, const float* injection, std::uint32_t rows,
    float* out, cudaStream_t stream) {
    const std::size_t total = std::size_t{rows} * kWide;
    if (!total) return;
    inject_kernel<<<blocks_for(total, 256U), 256U, 0, stream>>>(hyper, hidden, injection, out, total);
    check(cudaGetLastError(), "FP32 stream inject launch");
}
void draft_tap(const float* in, std::uint32_t rows, std::uint16_t* out, cudaStream_t stream) {
    const std::size_t total = std::size_t{rows} * kWide;
    if (!total) return;
    draft_tap_kernel<<<blocks_for(total, 256U), 256U, 0, stream>>>(in, out, total);
    check(cudaGetLastError(), "FP32 stream draft tap launch");
}
void combine(const std::uint16_t* shared, const std::uint16_t* routed, std::uint32_t rows, std::uint16_t* out, cudaStream_t stream) {
    const std::size_t total = std::size_t{rows} * kHidden;
    if (!total) return;
    combine_kernel<<<blocks_for(total, 256U), 256U, 0, stream>>>(shared, routed, out, total);
    check(cudaGetLastError(), "combine launch");
}
void combine_inject(const std::uint16_t* hyper, const std::uint16_t* shared, const std::uint16_t* routed,
    const float* injection, std::uint32_t rows, std::uint16_t* out, cudaStream_t stream) {
    const std::size_t total = std::size_t{rows} * kWide;
    if (!total) return;
    const bool aligned = ((reinterpret_cast<std::uintptr_t>(hyper) | reinterpret_cast<std::uintptr_t>(shared) |
                           reinterpret_cast<std::uintptr_t>(routed) | reinterpret_cast<std::uintptr_t>(out)) & 15U) == 0U;
    if (aligned && rows <= 65535U && hc_inject_vec_enabled())
        combine_inject_vec_kernel<<<dim3((kWide / 8U + 255U) / 256U, rows), 256U, 0, stream>>>(hyper, shared, routed, injection, out);
    else
        combine_inject_kernel<<<blocks_for(total, 256U), 256U, 0, stream>>>(hyper, shared, routed, injection, out, total);
    check(cudaGetLastError(), "combine_inject launch");
}
void route_logits(const std::uint16_t* hidden, const float* gate_inp, std::uint32_t rows, float* logits, cudaStream_t stream) {
    if (!rows) return;
    // 9..16 rows (core::decode_rows_max): <= 8-row pieces (hidden / logits rows are dense; each row's logits are its own)
    if (rows > core::kDecodePieceRows && rows <= core::decode_rows_max() && decode_rows_enabled()) {
        for (std::uint32_t r0 = 0; r0 < rows; r0 += core::kDecodePieceRows)
            route_logits(hidden + std::size_t{r0} * kHidden, gate_inp, std::min(rows - r0, core::kDecodePieceRows),
                         logits + std::size_t{r0} * kExperts, stream);
        return;
    }
    if (rows <= 8U && decode_rows_enabled()) {
        switch (rows) {
        case 1: route_rows_r<1>(hidden, gate_inp, logits, stream); break;
        case 2: route_rows_r<2>(hidden, gate_inp, logits, stream); break;
        case 3: route_rows_r<3>(hidden, gate_inp, logits, stream); break;
        case 4: route_rows_r<4>(hidden, gate_inp, logits, stream); break;
        case 5: route_rows_r<5>(hidden, gate_inp, logits, stream); break;
        case 6: route_rows_r<6>(hidden, gate_inp, logits, stream); break;
        case 7: route_rows_r<7>(hidden, gate_inp, logits, stream); break;
        default: route_rows_r<8>(hidden, gate_inp, logits, stream); break;
        }
        check(cudaGetLastError(), "route logits rows launch");
        return;
    }
#if defined(STRIX_QWEN_CUDA_HAS_CUBLASLT) && !defined(__HIPCC__)
    if (hc_lt::try_route_logits(hidden, gate_inp, rows, logits, stream)) return;
#endif
    route_logits_kernel<<<dim3((rows + kRtRows - 1U) / kRtRows, kExperts / kRtExperts), 256U, 0, stream>>>(hidden, gate_inp, rows, logits);
    check(cudaGetLastError(), "route logits launch");
}
void route_logits(const float* hidden, const float* gate_inp, std::uint32_t rows, float* logits, cudaStream_t stream) {
    if (!rows) return;
    route_logits_kernel<<<dim3((rows + kRtRows - 1U) / kRtRows, kExperts / kRtExperts), 256U, 0, stream>>>(hidden, gate_inp, rows, logits);
    check(cudaGetLastError(), "FP32 input route logits launch");
}
void route_select(const float* logits, std::uint32_t rows, std::uint32_t top_k, bool normalize, const am::Tables& tables,
    std::uint32_t* ids, float* weights, cudaStream_t stream) {
    static_assert(kExperts % moe::kGfx1151RouteLanes == 0U && kTopK <= moe::kGfx1151RouteMaxTopK);  // 512 (Flash Next) or 256 (Qwen4)
    static_assert(STRIX_QWEN_EXP_SHAPE != 0 || kExperts == moe::kGfx1151RouteExperts, "Flash Next: the 512-expert route instance");
    if (top_k == 0U || top_k > moe::kGfx1151RouteMaxTopK)
        throw std::invalid_argument("qwen_hc route_select: top_k must be 1.." + std::to_string(moe::kGfx1151RouteMaxTopK));
#if defined(STRIX_QWEN_CUDA_HAS_CUBLASLT) && !defined(__HIPCC__)
    if constexpr (kExperts == 256U) {
        if (hc_lt::route_fast_enabled() && rows >= 256U && top_k == 8U) {
            hc_lt::fast_route_select_256_kernel<8U><<<(rows + 7U) / 8U, 256U, 0, stream>>>(logits, rows, normalize, ids, weights);
            check(cudaGetLastError(), "route select fast launch");
            return;
        }
    }
#endif
    const moe::RoutePolicy policy{.score = moe::RouteScore::softmax, .experts = kExperts, .top_k = top_k,
                                  .renormalize = normalize, .renorm_eps = 0.0F, .math = moe::RouteMath::gfx1151_v1};
    // The MoE consumer reports invalid_route from sentinel IDs and nonfinite weights.
    check(core::launch_gfx1151_softmax_route<kExperts>(policy, logits, ids, weights, nullptr, rows, tables, stream),
          "route select launch");
}
void lm_head(const std::uint16_t* hidden, const void* output_q8, std::uint32_t vocab, float* logits, cudaStream_t stream) {
    if (!vocab) return;
    lm_head_kernel<<<(vocab + 7U) / 8U, 256U, 0, stream>>>(hidden, static_cast<const unsigned char*>(output_q8), vocab, logits);
    check(cudaGetLastError(), "lm head launch");
}
void lm_head_rows(const std::uint16_t* hidden, std::uint64_t hidden_stride, std::uint32_t rows, const void* output_q8,
    std::uint32_t vocab, float* logits, std::uint64_t logits_stride, cudaStream_t stream) {
    if (!vocab || !rows) return;
    const auto* w = static_cast<const unsigned char*>(output_q8);
    static const bool tile = strix::envcfg::flag("STRIX_QRTX_HEAD_ROWS_TILE", true);
    const auto go = [&](auto r_tag, auto rpw_tag) {
        constexpr unsigned R = decltype(r_tag)::value, RPW = decltype(rpw_tag)::value;
        lm_head_rows_kernel<R, RPW><<<(vocab + 8U * RPW - 1U) / (8U * RPW), 256U, 0, stream>>>(hidden, hidden_stride, w, vocab,
                                                                                            logits, logits_stride);
    };
    const auto pick = [&](auto r_tag) {
        if (tile) go(r_tag, std::integral_constant<unsigned, 8U>{});
        else go(r_tag, std::integral_constant<unsigned, 1U>{});
    };
    switch (rows) {
    case 1: pick(std::integral_constant<unsigned, 1U>{}); break;
    case 2: pick(std::integral_constant<unsigned, 2U>{}); break;
    case 3: pick(std::integral_constant<unsigned, 3U>{}); break;
    case 4: pick(std::integral_constant<unsigned, 4U>{}); break;
    case 5: pick(std::integral_constant<unsigned, 5U>{}); break;
    case 6: pick(std::integral_constant<unsigned, 6U>{}); break;
    case 7: pick(std::integral_constant<unsigned, 7U>{}); break;
    case 8: pick(std::integral_constant<unsigned, 8U>{}); break;
    default: throw std::invalid_argument("qwen_hc lm_head_rows: rows must be 1..8");
    }
    check(cudaGetLastError(), "lm head rows launch");
}
std::uint32_t first_max_token(const float* logits, std::size_t count) {  // select_greedy_token, src/serial_request.cpp:12-55
    if (count == 0U || count > 0x100000000ULL) throw std::invalid_argument("greedy selection vocabulary size is invalid");
    std::uint32_t best = 0;
    float best_value = 0.0F;
    bool initialized = false;
    for (std::size_t i = 0; i < count; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) throw std::invalid_argument("greedy selection logits must be finite");
        if (!initialized || v > best_value) { initialized = true; best_value = v; best = static_cast<std::uint32_t>(i); }
    }
    return best;
}

}  // namespace strix::cuda::qwen_hc
