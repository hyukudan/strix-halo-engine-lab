// CUDA GDN prefill core, bit-identical to the HIP tiled prefill (see include/strix/cuda/qwen_gdn.hpp).
//
// Every floating-point operation is one explicit IEEE intrinsic with the HIP operands; the HIP order comes from the gfx1151
// ISA (gfx1151 disassembly of hip_gdn_launcher, engine bf60d9d2):
//   gates  _ZN5strix12_GLOBAL__N_124gdn_prefill_gates_kernelILj8ELj2EEEvPKtmPKfS5_NS0_14GdnPrefillRowsEPKvNS0_15SmallWeightKindES8_S9_jj
//          (.s:113457): lane chains v_fmac_f32 / v_dual_fmac_f32 (:113561-113585); asm v_add_f32 trees (:113630-113879);
//          softplus: !(x > 20) (:114006), expf (v_mul 0x3fb8aa3b, v_fma, v_exp, v_ldexp), log1pf (v_frexp_mant :114032 ...),
//          a*softplus v_mul; beta: expf(-x) with negated constants (:114180-114185), 1 + e, IEEE division (v_div_fmas :114213);
//   conv   _ZN5strix12_GLOBAL__N_123gdn_prefill_conv_kernelILj8ELj32EEEvNS0_14GdnPrefillRowsEjPtPKvNS0_15SmallWeightKindEjjf
//          (.s:116154): q_scale = v_rsq_f32(128) with subnormal scaling (:117327); tap chain v_fma_f32 x,w,0 then v_fmac
//          (:117473-117503); silu division v_div_fixup (:117617); bf16 RNE v_bfe/v_add3/v_and; squares v_mul; key_sum
//          v_permlanex16 (:117659) + row_shl 8,4,2,1 (:117681) + readfirstlane (:117685); s_add_f32 eps (:117686);
//          v_rsq_f32 (:117694); (inv*value) then *q_scale (:117703);
//   lanes  _ZN5strix12_GLOBAL__N_124gdn_prefill_lanes_kernelILNS_19GdnRecurrentStorageE0ELj4ELj8ELj8EEEvNS0_14GdnPrefillRowsEjPfj
//          (.s:152370): decay = expf(gate) at commit (:152642-152660); v_mul S*decay, v_mul S*k (:152831-152899), in-lane
//          v_add tree, row_xmask:2 then :1 (:152913-152918), v_sub value-pred (:152921), v_mul *beta (:152924),
//          v_fmac S += k*delta (:152927-152971), then S*q and the same tree;
//   norm   _ZN5strix12_GLOBAL__N_128gdn_prefill_norm_rows_kernelILj8ELb0EEEvNS0_14GdnPrefillRowsEjjPKvNS0_15SmallWeightKindEjfPaPf
//          (.s:156427): key_sum (v_permlanex16 :156512, readfirstlane :156539); IEEE division by 128 (v_div_fixup :156644);
//          v_add eps (:156647); v_rsq_f32 (:156656); inv*v (:156667), *w (:156670), gate*(.) (:156674) with
//          gate = 1/(1+expf(-z)).
#include "strix/cuda/qwen_gdn.hpp"
#include "strix/cuda/qwen_gdn_prepass.hpp"
#include "strix/cuda_core/gdn_chunk.hpp"
#include "strix/gdn_prefill_overlap.hpp"
#include <cuda_fp16.h>
#include "../../../attn_core/recurrent_state.hpp"
#include "../../core/recur_lanes.cuh"

#include "strix/env_flags.hpp"
#include "qwen_turbo_mode.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strix::cuda::qwen_gdn {
namespace {

#include "cuda/core/recur_prefill_body.inc"

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("qwen_gdn ") + what + ": " + cudaGetErrorString(e));
}
void check_rows(const Rows& rows) {
    if (!rows.qkv || !rows.z || !rows.beta || !rows.gate || !rows.core || !rows.stride)
        throw std::invalid_argument("qwen_gdn: missing row workspace");
}


bool decode_fused_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_GDN_DECODE", true);
    return on;
}
// prefill two-stream overlap (launch_core_overlap); 0 = the serial K3..K6 order
bool overlap_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_GDN_OVERLAP", true);
    return on;
}
void check_aligned(const Rows& rows) {
    if (rows.stride % 4U || reinterpret_cast<std::uintptr_t>(rows.qkv) % 16U)
        throw std::invalid_argument("qwen_gdn: qkv rows must be 16-byte aligned");
}
// 0 f32 | 1 f16 window/prefill | 2 f16 per-row | 3 bf16 window/prefill | 4 bf16 per-row (round_each_row is meaningless for f32: same code)
unsigned state_mode(const Tuning& tuning) {
    switch (tuning.state_type) {
    case RecurrentStateType::f32: return 0;
    case RecurrentStateType::f16: return tuning.round_each_row ? 2U : 1U;
    case RecurrentStateType::bf16: return tuning.round_each_row ? 4U : 3U;
    }
    throw std::invalid_argument("qwen_gdn: unknown recurrent state type");
}
// recurrence_dec_kernel launch: the recurrence blocks plus (raw_qkv != nullptr) the conv rollback blocks
void launch_recurrence_dec(const Rows& rows, std::uint32_t count, DevRef<float> state_in, DevRef<float> state_out,
    const float* raw_qkv, const std::uint16_t* before, std::uint16_t* conv_state, const amdmath::Tables& t, cudaStream_t stream,
    Tuning tuning) {
    const auto go = [&](auto kernel, unsigned g) {
        const unsigned rec = kValueHeads * (kHeadDim / 32U), extra = raw_qkv ? (kConvWidth + 32U * g - 1U) / (32U * g) : 0U;
        kernel<<<rec + extra, 32U * g, 0, stream>>>(rows, count, state_in, state_out, t, raw_qkv, before, conv_state);
    };
    const auto lanes = [&](auto select) {
        switch (tuning.lanes) {
        case 2: go(select(std::integral_constant<unsigned, 2>{}), 2); break;
        case 4: go(select(std::integral_constant<unsigned, 4>{}), 4); break;
        case 8: go(select(std::integral_constant<unsigned, 8>{}), 8); break;
        case 16: go(select(std::integral_constant<unsigned, 16>{}), 16); break;
        default: throw std::invalid_argument("qwen_gdn: lanes must be 2, 4, 8 or 16");
        }
    };
    switch (state_mode(tuning)) {
    case 0: lanes([](auto g) { return recurrence_dec_kernel<decltype(g)::value, RecurrentStateType::f32, false>; }); break;
    case 1: lanes([](auto g) { return recurrence_dec_kernel<decltype(g)::value, RecurrentStateType::f16, false>; }); break;
    case 2: lanes([](auto g) { return recurrence_dec_kernel<decltype(g)::value, RecurrentStateType::f16, true>; }); break;
    case 3: lanes([](auto g) { return recurrence_dec_kernel<decltype(g)::value, RecurrentStateType::bf16, false>; }); break;
    default: lanes([](auto g) { return recurrence_dec_kernel<decltype(g)::value, RecurrentStateType::bf16, true>; }); break;
    }
    check(cudaGetLastError(), "recurrence decode launch");
}
template <unsigned R>
void front_go(const std::uint16_t* input, std::uint64_t input_stride, const Rows& rows, const Weights& w, const amdmath::Tables& t,
    DevRef<std::uint16_t> conv_state, float* raw_qkv, cudaStream_t stream) {
    decode_front_kernel<R><<<kDecConvBlocks + kDecGateBlocks, 256, 0, stream>>>(input, input_stride, rows, w.beta, w.alpha, w.dt,
        w.a, w.conv, w.qk_l2_epsilon, t, conv_state, raw_qkv);
}
// K3 + K4 (+ raw copy) + K5 of a 1..8-row window: front kernel, then the recurrence with the decay folded in
void launch_decode_core(const std::uint16_t* input, std::uint64_t input_stride, const Rows& rows, std::uint32_t count,
    DevRef<std::uint16_t> conv_state, DevRef<float> state_in, DevRef<float> state_out, float* raw_qkv, const Weights& w,
    const amdmath::Tables& t, cudaStream_t stream, Tuning tuning) {
    switch (count) {
    case 1: front_go<1>(input, input_stride, rows, w, t, conv_state, raw_qkv, stream); break;
    case 2: front_go<2>(input, input_stride, rows, w, t, conv_state, raw_qkv, stream); break;
    case 3: front_go<3>(input, input_stride, rows, w, t, conv_state, raw_qkv, stream); break;
    case 4: front_go<4>(input, input_stride, rows, w, t, conv_state, raw_qkv, stream); break;
    case 5: front_go<5>(input, input_stride, rows, w, t, conv_state, raw_qkv, stream); break;
    case 6: front_go<6>(input, input_stride, rows, w, t, conv_state, raw_qkv, stream); break;
    case 7: front_go<7>(input, input_stride, rows, w, t, conv_state, raw_qkv, stream); break;
    default: front_go<8>(input, input_stride, rows, w, t, conv_state, raw_qkv, stream); break;
    }
    check(cudaGetLastError(), "decode front launch");
    launch_recurrence_dec(rows, count, state_in, state_out, nullptr, nullptr, nullptr, t, stream, tuning);
}
}  // namespace

std::size_t conv_scratch_bytes(std::uint32_t count) {
    return static_cast<std::size_t>((count + kConvChunk - 1U) / kConvChunk) * 3U * kConvWidth * sizeof(std::uint16_t);
}

void launch_gates(const std::uint16_t* input, std::uint64_t input_stride, const Rows& rows, std::uint32_t count,
    const Weights& w, const amdmath::Tables& t, cudaStream_t stream) {
    check_rows(rows);
    if (!count) return;
    constexpr unsigned R = 8, H = 4;
    gates_kernel<R, H><<<dim3(kValueHeads * 2U / H, (count + R - 1U) / R), 256, 0, stream>>>(input, input_stride, rows, count,
        w.beta, w.alpha, w.dt, w.a, t);
    check(cudaGetLastError(), "gates launch");
}

namespace {
void launch_conv_ref(const Rows& rows, std::uint32_t count, DevRef<std::uint16_t> conv_state, void* scratch, const Weights& w,
    const amdmath::Tables& t, cudaStream_t stream);
void launch_recurrence_ref(const Rows& rows, std::uint32_t count, DevRef<float> state_in, DevRef<float> state_out, void* scratch,
    const amdmath::Tables& t, cudaStream_t stream, Tuning tuning);
}  // namespace

void launch_conv(const Rows& rows, std::uint32_t count, std::uint16_t* conv_state, void* scratch, const Weights& w,
    const amdmath::Tables& t, cudaStream_t stream) {
    launch_conv_ref(rows, count, DevRef<std::uint16_t>{conv_state}, scratch, w, t, stream);
}

namespace {
void launch_conv_ref(const Rows& rows, std::uint32_t count, DevRef<std::uint16_t> conv_state, void* scratch, const Weights& w,
    const amdmath::Tables& t, cudaStream_t stream) {
    check_rows(rows);
    if (!count) return;
    if (rows.stride % 4U || reinterpret_cast<std::uintptr_t>(rows.qkv) % 16U)
        throw std::invalid_argument("qwen_gdn: qkv rows must be 16-byte aligned");
    auto* boundary = static_cast<std::uint16_t*>(scratch);
    conv_prepass_kernel<<<dim3((kConvWidth + 255U) / 256U, prepass::chunks(count)), 256, 0, stream>>>(rows, count, conv_state,
        boundary);
    check(cudaGetLastError(), "conv prepass launch");
    conv_kernel<<<dim3(kKeyHeads * 2U + kValueHeads, (count + kConvChunk - 1U) / kConvChunk), 256, 0, stream>>>(rows, count,
        boundary, w.conv, w.qk_l2_epsilon, t);
    check(cudaGetLastError(), "conv launch");
}
}  // namespace

void launch_conv_rollback(const float* raw_qkv, std::uint32_t keep, const std::uint16_t* before, std::uint16_t* conv_state,
    cudaStream_t stream) {
    conv_rollback_kernel<<<(kConvWidth + 255U) / 256U, 256, 0, stream>>>(raw_qkv, keep, before, conv_state);
    check(cudaGetLastError(), "conv rollback launch");
}

std::size_t decay_scratch_bytes(std::uint32_t count) { return static_cast<std::size_t>(count) * kValueHeads * sizeof(float); }
std::size_t core_scratch_bytes(std::uint32_t count) {
    return (conv_scratch_bytes(count) + 255U) / 256U * 256U + decay_scratch_bytes(count);
}

void launch_recurrence(const Rows& rows, std::uint32_t count, float* state, void* scratch, const amdmath::Tables& t,
    cudaStream_t stream, Tuning tuning) {
    launch_recurrence_split(rows, count, state, state, scratch, t, stream, tuning);
}

void launch_recurrence_split(const Rows& rows, std::uint32_t count, const float* state_in, float* state_out, void* scratch,
    const amdmath::Tables& t, cudaStream_t stream, Tuning tuning) {
    launch_recurrence_ref(rows, count, DevRef<float>{const_cast<float*>(state_in)}, DevRef<float>{state_out}, scratch, t, stream, tuning);
}

namespace {
void launch_recurrence_ref(const Rows& rows, std::uint32_t count, DevRef<float> state_in, DevRef<float> state_out, void* scratch,
    const amdmath::Tables& t, cudaStream_t stream, Tuning tuning) {
    check_rows(rows);
    if (!count) return;
    if (rows.stride % 4U || reinterpret_cast<std::uintptr_t>(rows.qkv) % 16U)
        throw std::invalid_argument("qwen_gdn: qkv rows must be 16-byte aligned");
    auto* decay = static_cast<float*>(scratch);
    decay_kernel<<<(count * kValueHeads + 255U) / 256U, 256, 0, stream>>>(rows, count, decay, t);
    check(cudaGetLastError(), "decay launch");
    const auto go = [&](auto kernel, unsigned g) {
        kernel<<<kValueHeads * (kHeadDim / 32U), 32U * g, 0, stream>>>(rows, count, state_in, state_out, decay);
    };
    const auto lanes = [&](auto select) {
        switch (tuning.lanes) {
        case 2: go(select(std::integral_constant<unsigned, 2>{}), 2); break;
        case 4: go(select(std::integral_constant<unsigned, 4>{}), 4); break;
        case 8: go(select(std::integral_constant<unsigned, 8>{}), 8); break;
        case 16: go(select(std::integral_constant<unsigned, 16>{}), 16); break;
        default: throw std::invalid_argument("qwen_gdn: lanes must be 2, 4, 8 or 16");
        }
    };
    switch (state_mode(tuning)) {
    case 0: lanes([](auto g) { return recurrence_kernel<decltype(g)::value, RecurrentStateType::f32, false>; }); break;
    case 1: lanes([](auto g) { return recurrence_kernel<decltype(g)::value, RecurrentStateType::f16, false>; }); break;
    case 2: lanes([](auto g) { return recurrence_kernel<decltype(g)::value, RecurrentStateType::f16, true>; }); break;
    case 3: lanes([](auto g) { return recurrence_kernel<decltype(g)::value, RecurrentStateType::bf16, false>; }); break;
    default: lanes([](auto g) { return recurrence_kernel<decltype(g)::value, RecurrentStateType::bf16, true>; }); break;
    }
    check(cudaGetLastError(), "recurrence launch");
}
}  // namespace

void launch_commit_replay(const Rows& rows, std::uint32_t keep, const float* state_in, float* state_out, const float* raw_qkv,
    const std::uint16_t* conv_before, std::uint16_t* conv_state, void* scratch, const amdmath::Tables& t, cudaStream_t stream,
    Tuning tuning) {
    if (decode_fused_enabled() && keep) {
        check_rows(rows);
        check_aligned(rows);
        launch_recurrence_dec(rows, keep, DevRef<float>{const_cast<float*>(state_in)}, DevRef<float>{state_out}, raw_qkv, conv_before,
            conv_state, t, stream, tuning);
        return;
    }
    launch_recurrence_split(rows, keep, state_in, state_out, scratch, t, stream, tuning);
    launch_conv_rollback(raw_qkv, keep, conv_before, conv_state, stream);
}

void launch_norm(const Rows& rows, std::uint32_t count, const Weights& w, const amdmath::Tables& t, cudaStream_t stream,
    const A8Out* a8) {
    check_rows(rows);
    if (!count) return;
    const unsigned blocks = (count * kValueHeads + 7U) / 8U;
    if (a8) norm_kernel<true><<<blocks, 256, 0, stream>>>(rows, count, w.norm, w.rms_epsilon, t, a8->codes, a8->deltas);
    else norm_kernel<false><<<blocks, 256, 0, stream>>>(rows, count, w.norm, w.rms_epsilon, t, nullptr, nullptr);
    check(cudaGetLastError(), "norm launch");
}

void launch_core(const std::uint16_t* input, std::uint64_t input_stride, const Rows& rows, std::uint32_t count,
    std::uint16_t* conv_state, float* state, void* scratch, const Weights& w, const amdmath::Tables& t, cudaStream_t stream,
    const A8Out* a8, Tuning tuning) {
    launch_core_overlap(input, input_stride, rows, count, conv_state, state, scratch, w, t, stream, a8, tuning, overlap_enabled());
}

namespace {
// The auxiliary stream and events of the calling thread on the current device, created on first use (thread-local: the
// event records and waits of one call never interleave with another thread's). nullptr = run serially.
constexpr int kOverlapDevices = 16;
constexpr unsigned kOverlapEvents = 2U * gdn_overlap::kMaxSegments + 2U;  // fork, ready[], done[], join
struct OverlapLanes {
    cudaStream_t aux = nullptr;
    cudaEvent_t ev[kOverlapEvents] = {};
    bool tried = false;
    OverlapLanes() = default;
    OverlapLanes(const OverlapLanes&) = delete;
    OverlapLanes& operator=(const OverlapLanes&) = delete;
    ~OverlapLanes() { release(); }
    void release() {
        for (cudaEvent_t& e : ev) {
            if (e) (void)cudaEventDestroy(e);
            e = nullptr;
        }
        if (aux) (void)cudaStreamDestroy(aux);
        aux = nullptr;
    }
};
OverlapLanes* overlap_lanes(cudaStream_t stream) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    int device = 0;
    if (capture != cudaStreamCaptureStatusNone || cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kOverlapDevices)
        return nullptr;
    thread_local OverlapLanes lanes[kOverlapDevices];
    OverlapLanes& l = lanes[device];
    if (!l.tried) {
        l.tried = true;
        bool ok = cudaStreamCreateWithFlags(&l.aux, cudaStreamNonBlocking) == cudaSuccess;
        for (unsigned i = 0; ok && i < kOverlapEvents; ++i)
            ok = cudaEventCreateWithFlags(&l.ev[i], cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            (void)cudaGetLastError();
            l.release();
        }
    }
    return l.aux ? &l : nullptr;
}
}  // namespace

namespace gdn_tc {
bool fast_conv_enabled();
int chunk_mode();
bool chunk_enabled();
}  // namespace gdn_tc

void launch_core_overlap(const std::uint16_t* input, std::uint64_t input_stride, const Rows& rows, std::uint32_t count,
    std::uint16_t* conv_state, float* state, void* scratch, const Weights& w, const amdmath::Tables& t, cudaStream_t stream,
    const A8Out* a8, Tuning tuning, bool overlap) {
    // Do not bypass fast conv or chunked TC scan when enabled.
    const bool use_overlap = overlap && tuning.state_type == RecurrentStateType::f32 &&
                             !(count >= 64U && (gdn_tc::chunk_enabled() || gdn_tc::fast_conv_enabled()));
    const auto plan = gdn_overlap::plan(count, use_overlap);
    OverlapLanes* lanes = plan.n > 1U ? overlap_lanes(stream) : nullptr;
    if (!lanes) {
        launch_core_split(input, input_stride, rows, count, conv_state, state, state, nullptr, scratch, w, t, stream, a8, tuning);
        return;
    }
    check_rows(rows);
    // the whole call's scratch layout: conv boundaries of chunk c at c * 3 rows, decays of row r at r * kValueHeads; a
    // segment starting at a multiple of gdn_overlap::kAlign uses exactly its part of both
    auto* bytes = static_cast<unsigned char*>(scratch);
    auto* decay = reinterpret_cast<float*>(bytes + (conv_scratch_bytes(count) + 255U) / 256U * 256U);
    cudaStream_t aux = lanes->aux;
    cudaEvent_t* ready = lanes->ev + 1;
    cudaEvent_t* done = lanes->ev + 1 + gdn_overlap::kMaxSegments;
    const auto part = [&](std::uint32_t first) {
        const std::uint64_t o = std::uint64_t{first} * rows.stride;
        return Rows{rows.qkv + o, rows.z + o, rows.beta + o, rows.gate + o, rows.core + o, rows.stride};
    };
    const auto front = [&](std::uint32_t i) {  // K3 + K4 of segment i on the auxiliary stream
        const std::uint32_t first = gdn_overlap::first_row(plan, i), n = gdn_overlap::segment_rows(plan, count, i);
        const Rows r = part(first);
        launch_gates(input + std::uint64_t{first} * input_stride, input_stride, r, n, w, t, aux);
        launch_conv(r, n, conv_state, bytes + conv_scratch_bytes(first), w, t, aux);
        check(cudaEventRecord(ready[i], aux), "overlap ready");
    };
    check(cudaEventRecord(lanes->ev[0], stream), "overlap fork");
    check(cudaStreamWaitEvent(aux, lanes->ev[0], 0), "overlap fork wait");
    front(0);
    for (std::uint32_t i = 0; i < plan.n; ++i) {
        const std::uint32_t first = gdn_overlap::first_row(plan, i), n = gdn_overlap::segment_rows(plan, count, i);
        const Rows r = part(first);
        check(cudaStreamWaitEvent(stream, ready[i], 0), "overlap ready wait");
        launch_recurrence_split(r, n, state, state, decay + std::uint64_t{first} * kValueHeads, t, stream, tuning);
        check(cudaEventRecord(done[i], stream), "overlap done");
        if (i + 1U < plan.n) front(i + 1U);
        check(cudaStreamWaitEvent(aux, done[i], 0), "overlap done wait");
        A8Out part_a8{};
        if (a8)
            part_a8 = A8Out{a8->codes + std::uint64_t{first} * kValueWidth,
                            a8->deltas + std::uint64_t{first / kA8Pitch} * (kValueWidth / 32U * kA8Pitch)};
        launch_norm(r, n, w, t, aux, a8 ? &part_a8 : nullptr);
    }
    check(cudaEventRecord(lanes->ev[kOverlapEvents - 1U], aux), "overlap join");
    check(cudaStreamWaitEvent(stream, lanes->ev[kOverlapEvents - 1U], 0), "overlap join wait");
}

namespace gdn_tc {
namespace gc = ::strix::gdn_chunk;
namespace tcs = gc::tc;
using L = gc::Layout;
constexpr int C = static_cast<int>(gc::kChunk);
constexpr int D = static_cast<int>(gc::kDim);
constexpr int WTS = static_cast<int>(tcs::kWtStride), QS = static_cast<int>(tcs::kQStride),
              KS = static_cast<int>(tcs::kKStride), US = static_cast<int>(tcs::kUStride),
              PTS = static_cast<int>(tcs::kPtStride);
constexpr int SWT = static_cast<int>(tcs::Stage::wt), SQ = static_cast<int>(tcs::Stage::q),
              SK = static_cast<int>(tcs::Stage::k), SU = static_cast<int>(tcs::Stage::u),
              SPT = static_cast<int>(tcs::Stage::pt), SG = static_cast<int>(tcs::Stage::g),
              SFL = static_cast<int>(tcs::Stage::floats);

__device__ __forceinline__ std::uint32_t to_tf32(float x) {
    std::uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mma_tf32(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
struct Tf32Pair { std::uint32_t hi, lo; };
__device__ __forceinline__ Tf32Pair split_tf32(float x) {
    const std::uint32_t hi = to_tf32(x);
    return {hi, to_tf32(x - __uint_as_float(hi))};
}
__device__ __forceinline__ void mma_tf32x3(float (&d)[4], const std::uint32_t (&ah)[4], const std::uint32_t (&al)[4],
                                           Tf32Pair b0, Tf32Pair b1) {
    mma_tf32(d, al, b0.hi, b1.hi);
    mma_tf32(d, ah, b0.lo, b1.lo);
    mma_tf32(d, ah, b0.hi, b1.hi);
}
__device__ __forceinline__ void mma_tf32x3_apart(float (&d)[4], float (&ds)[4], const std::uint32_t (&ah)[4],
                                                 const std::uint32_t (&al)[4], Tf32Pair b0, Tf32Pair b1) {
    mma_tf32(ds, al, b0.hi, b1.hi);
    mma_tf32(ds, ah, b0.lo, b1.lo);
    mma_tf32(d, ah, b0.hi, b1.hi);
}
__device__ __forceinline__ void cp16z(float* dst, const float* src, bool valid) {
    const auto s = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

#include "../../core/recur_chunk_tf32_body.inc"

// The device uses gc::chunks(), whose round-up addition must also fit in uint32_t.
template <typename T, std::size_t ElementsPerChunk>
T* chunk_workspace(std::uint32_t count, const char* label) {
    constexpr auto max_bytes = (std::numeric_limits<std::size_t>::max)();
    static_assert(ElementsPerChunk > 0 && ElementsPerChunk <= max_bytes / sizeof(T));
    constexpr auto stride = ElementsPerChunk * sizeof(T);
    if (count > (std::numeric_limits<std::uint32_t>::max)() - (gc::kChunk - 1U) ||
        gc::chunks(count) > max_bytes / stride)
        throw std::overflow_error(std::string("qwen_gdn ") + label + " size overflow");
    const auto bytes = gc::chunks(count) * stride;
    thread_local T* ws = nullptr;
    thread_local std::size_t capacity = 0;
    if (bytes <= capacity) return ws;

    // Release before measuring so growth can reuse the old allocation's budget.
    if (ws) {
        check(cudaFree(ws), "release chunk workspace");
        ws = nullptr;
        capacity = 0;
    }
    T* next = nullptr;
    const cudaError_t err = cudaMalloc(&next, bytes);
    if (err != cudaSuccess) {
        std::size_t available = 0, total = 0;
        const bool have_info = cudaMemGetInfo(&available, &total) == cudaSuccess;
        throw std::runtime_error(std::string("qwen_gdn ") + label + " (" + std::to_string(bytes) +
                                 " bytes" + (have_info ? ", cudaMemGetInfo free " + std::to_string(available) + " bytes" : "") +
                                 "): " + cudaGetErrorString(err));
    }
    ws = next;
    capacity = bytes;
    return ws;
}

// BF16 Tensor Core chunkwise GDN (mode 3): 2x smaller ws (BF16), 2x faster MMA (m16n8k16), 256 CTAs (>= 188 SMs!).
namespace bf16c {
constexpr int kWS = D + 8;   // 136 bf16 (272 B, conflict-free)
constexpr int kPS = C + 8;   // 24 bf16 (48 B)
constexpr int kUS32 = 32 + 8; // 40 bf16 (80 B) for kCtaCols=32
constexpr std::size_t kBlkW = std::size_t{C} * D;   // 2048 bf16
constexpr std::size_t kBlkU = std::size_t{C} * D;   // 2048 bf16
constexpr std::size_t kBlkP = std::size_t{C} * C;   // 256 bf16
constexpr std::size_t kBlkG = std::size_t{C} * 2;   // 16 fp32 = 32 bf16 slots
constexpr std::size_t kBlkHalfs = kBlkW + kBlkU + kBlkP + kBlkG;  // 4,384 bf16 = 8,768 B/chunk/head
constexpr std::size_t kQkHalfs = 2ULL * C * D;  // Q[16,128] + K[16,128] per (chunk, key_head)

__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16z_u16(void* dst, const void* src, bool valid) {
    const auto s = static_cast<std::uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

#include "../../core/recur_chunk_bf16_body.inc"

// Allocate both planes together so the budget covers the entire BF16 launch.
constexpr std::size_t kPrepElements = kValueHeads * kBlkHalfs;
constexpr std::size_t kTotalElements = kPrepElements + kKeyHeads * kQkHalfs;
static_assert(kPrepElements * sizeof(std::uint16_t) % 16 == 0);

template <RecurrentStateType ST>
void launch_scan_c32(const Rows& rows, const std::uint16_t* ws16, const std::uint16_t* qk16,
    const float* state_in, float* state_out, std::uint32_t count, cudaStream_t stream) {
    static std::uint64_t attr_mask = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    const std::uint64_t bit = (dev >= 0 && dev < 64) ? (std::uint64_t{1} << dev) : 0ULL;
    if (!bit || (attr_mask & bit) == 0ULL) {
        check(cudaFuncSetAttribute(chunk_scan_bf16_c32_kernel<ST>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(kSmemBytes32)), "gdn bf16 chunk smem");
        attr_mask |= bit;
    }
    chunk_scan_bf16_c32_kernel<ST><<<dim3(kValueHeads, gc::kDim / 32U), 64, kSmemBytes32, stream>>>(
        rows, ws16, qk16, state_in, state_out, count);
    check(cudaGetLastError(), "gdn bf16 chunk scan");
}
}  // namespace bf16c

int chunk_mode() {
    static const int env = [] {
        const char* e = strix::envcfg::text("STRIX_QRTX_GDN_CHUNK");
        if (!e || !e[0]) return -1;
        return std::atoi(e);
    }();
    return env >= 0 ? env : (qwen_turbo_mode::active() ? 3 : 0);
}
bool chunk_enabled() { return chunk_mode() > 0; }
bool fast_conv_enabled() {
    static int env = -2;
    return qwen_turbo_mode::flag_or_turbo("STRIX_QRTX_GDN_FAST_CONV", env);
}

float* ensure_ws(std::uint32_t count) {
    return chunk_workspace<float, gc::workspace_floats(kValueHeads, gc::kChunk)>(count, "TF32 chunk workspace");
}

void launch_chunk(const Rows& rows, std::uint32_t count, const float* state_in, float* state_out, cudaStream_t stream) {
    float* ws = ensure_ws(count);
    chunk_prep_qwen_kernel<<<dim3(gc::chunks(count), kValueHeads), 128, 0, stream>>>(rows, ws, count);
    check(cudaGetLastError(), "gdn chunk prep");
    if (chunk_mode() == 2) {
        static bool attr2 = false;
        if (!attr2) {
            check(cudaFuncSetAttribute(chunk_scan_tf32_fast_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(tcs::kSmemBytes)), "gdn chunk2 smem");
            attr2 = true;
        }
        chunk_scan_tf32_fast_kernel<<<dim3(kValueHeads, gc::kDim / 32U), 64, tcs::kSmemBytes, stream>>>(
            rows, ws, state_in, state_out, count);
        check(cudaGetLastError(), "gdn chunk scan tf32 fast");
        return;
    }
    static bool attr_done = false;
    if (!attr_done) {
        check(cudaFuncSetAttribute(chunk_scan_tc_qwen_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(tcs::kSmemBytes)), "gdn chunk smem");
        attr_done = true;
    }
    chunk_scan_tc_qwen_kernel<<<dim3(kValueHeads, gc::kDim / tcs::kCtaCols), 128, tcs::kSmemBytes, stream>>>(
        rows, ws, state_in, state_out, count);
    check(cudaGetLastError(), "gdn chunk scan tc");
}
}  // namespace gdn_tc

void launch_core_split(const std::uint16_t* input, std::uint64_t input_stride, const Rows& rows, std::uint32_t count,
    std::uint16_t* conv_state, const float* state_in, float* state_out, float* raw_qkv, void* scratch, const Weights& w,
    const amdmath::Tables& t, cudaStream_t stream, const A8Out* a8, Tuning tuning) {
    if (count >= 1 && count <= 8 && decode_fused_enabled()) {
        check_rows(rows);
        check_aligned(rows);
        launch_decode_core(input, input_stride, rows, count, DevRef<std::uint16_t>{conv_state}, DevRef<float>{const_cast<float*>(state_in)},
            DevRef<float>{state_out}, raw_qkv, w, t, stream, tuning);
        launch_norm(rows, count, w, t, stream, a8);
        return;
    }
    static const bool gprof = strix::envcfg::flag("STRIX_QRTX_GDN_PROF", false);
    static double t_gt = 0, t_cv = 0, t_pr = 0, t_sc = 0, t_nm = 0;
    static unsigned gc_cnt = 0;
    const bool dop = gprof && count >= 256U;
    cudaEvent_t ev[6];
    if (dop) { for (int i = 0; i < 6; ++i) cudaEventCreate(&ev[i]); cudaEventRecord(ev[0], stream); }
    const bool use_fast = count >= 64U && (gdn_tc::fast_conv_enabled() || gdn_tc::chunk_enabled());
    if (use_fast) {
        constexpr unsigned R = 8;
        gdn_tc::gates_fast_all_kernel<R><<<(count + R - 1U) / R, 256, 0, stream>>>(
            input, input_stride, rows, count, w.beta, w.alpha, w.dt, w.a);
        check(cudaGetLastError(), "gates fast launch");
    } else {
        launch_gates(input, input_stride, rows, count, w, t, stream);
    }
    if (raw_qkv)
        check(cudaMemcpy2DAsync(raw_qkv, std::size_t{kConvWidth} * 4U, rows.qkv, rows.stride * 4U, std::size_t{kConvWidth} * 4U, count,
            cudaMemcpyDeviceToDevice, stream), "raw qkv copy");
    if (dop) cudaEventRecord(ev[1], stream);
    if (count >= 64U && gdn_tc::fast_conv_enabled()) {
        const unsigned chunks = (count + kConvChunk - 1U) / kConvChunk;
        auto* boundary = static_cast<std::uint16_t*>(scratch);
        conv_prepass_kernel<<<dim3((kConvWidth + 255U) / 256U, prepass::chunks(count)), 256, 0, stream>>>(
            rows, count, DevRef<std::uint16_t>{conv_state}, boundary);
        check(cudaGetLastError(), "conv prepass fast");
        gdn_tc::conv_fast_vec_kernel<<<dim3(kKeyHeads * 2U + kValueHeads, chunks), 256, 0, stream>>>(
            rows, count, boundary, w.conv, w.qk_l2_epsilon);
        check(cudaGetLastError(), "conv fast vec");
    } else {
        launch_conv(rows, count, conv_state, scratch, w, t, stream);
    }
    if (dop) cudaEventRecord(ev[2], stream);
    // Preserve Tensor Core BF16 chunked GDN scan (mode 3, default in CUDA TURBO) when typed state runs under
    // window cadence (!tuning.round_each_row): chunk_scan_bf16_c32_kernel<ST> carries FP32 in registers across
    // the prefill block and narrows once on store. Per-row rounding (round_each_row == true) and TF32 modes 1/2
    // fall back to launch_recurrence_split for typed 16-bit states.
    const bool tc_bf16_chunk_admitted = gdn_tc::chunk_mode() == 3 &&
        (tuning.state_type == RecurrentStateType::f32 || !tuning.round_each_row);
    if (count >= 64U && gdn_tc::chunk_enabled() &&
        (tuning.state_type == RecurrentStateType::f32 || tc_bf16_chunk_admitted)) {
        if (gdn_tc::chunk_mode() == 3) {
            auto* ws16 = gdn_tc::chunk_workspace<std::uint16_t, gdn_tc::bf16c::kTotalElements>(
                count, "BF16 chunk and Q/K workspace");
            auto* qk16 = ws16 + gdn_tc::bf16c::kPrepElements * gdn_tc::gc::chunks(count);
            gdn_tc::bf16c::chunk_prep_bf16_kernel<<<dim3(gdn_tc::gc::chunks(count), kValueHeads), 128, 0, stream>>>(rows, ws16, qk16, count);
            check(cudaGetLastError(), "gdn bf16 chunk prep");
            if (dop) cudaEventRecord(ev[3], stream);
            switch (tuning.state_type) {
            case RecurrentStateType::f32:
                gdn_tc::bf16c::launch_scan_c32<RecurrentStateType::f32>(rows, ws16, qk16, state_in, state_out, count, stream);
                break;
            case RecurrentStateType::bf16:
                gdn_tc::bf16c::launch_scan_c32<RecurrentStateType::bf16>(rows, ws16, qk16, state_in, state_out, count, stream);
                break;
            case RecurrentStateType::f16:
                gdn_tc::bf16c::launch_scan_c32<RecurrentStateType::f16>(rows, ws16, qk16, state_in, state_out, count, stream);
                break;
            }
        } else {
            float* ws = gdn_tc::ensure_ws(count);
            gdn_tc::chunk_prep_qwen_kernel<<<dim3(gdn_tc::gc::chunks(count), kValueHeads), 128, 0, stream>>>(rows, ws, count);
            check(cudaGetLastError(), "gdn chunk prep");
            if (dop) cudaEventRecord(ev[3], stream);
            if (gdn_tc::chunk_mode() == 2) {
                static std::uint64_t attr2_mask = 0;
                int dev = 0;
                cudaGetDevice(&dev);
                const std::uint64_t bit = (dev >= 0 && dev < 64) ? (std::uint64_t{1} << dev) : 0ULL;
                if (!bit || (attr2_mask & bit) == 0ULL) {
                    check(cudaFuncSetAttribute(gdn_tc::chunk_scan_tf32_fast_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(gdn_tc::tcs::kSmemBytes)), "gdn chunk2 smem");
                    attr2_mask |= bit;
                }
                gdn_tc::chunk_scan_tf32_fast_kernel<<<dim3(kValueHeads, gdn_tc::gc::kDim / 32U), 64, gdn_tc::tcs::kSmemBytes, stream>>>(
                    rows, ws, state_in, state_out, count);
                check(cudaGetLastError(), "gdn chunk scan tf32 fast");
            } else {
                static std::uint64_t attr_done_mask = 0;
                int dev = 0;
                cudaGetDevice(&dev);
                const std::uint64_t bit = (dev >= 0 && dev < 64) ? (std::uint64_t{1} << dev) : 0ULL;
                if (!bit || (attr_done_mask & bit) == 0ULL) {
                    check(cudaFuncSetAttribute(gdn_tc::chunk_scan_tc_qwen_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               static_cast<int>(gdn_tc::tcs::kSmemBytes)), "gdn chunk smem");
                    attr_done_mask |= bit;
                }
                gdn_tc::chunk_scan_tc_qwen_kernel<<<dim3(kValueHeads, gdn_tc::gc::kDim / gdn_tc::tcs::kCtaCols), 128, gdn_tc::tcs::kSmemBytes, stream>>>(
                    rows, ws, state_in, state_out, count);
                check(cudaGetLastError(), "gdn chunk scan tc");
            }
        }
    } else {
        if (dop) cudaEventRecord(ev[3], stream);
        launch_recurrence_split(rows, count, state_in, state_out,
            static_cast<unsigned char*>(scratch) + (conv_scratch_bytes(count) + 255U) / 256U * 256U, t, stream, tuning);
    }
    if (dop) cudaEventRecord(ev[4], stream);
    if (use_fast && !a8 && (rows.stride % 4U == 0U)) {
        gdn_tc::norm_fast_kernel<<<(count * kValueHeads + 7U) / 8U, 256, 0, stream>>>(rows, count, w.norm, w.rms_epsilon);
        check(cudaGetLastError(), "norm fast launch");
    } else {
        launch_norm(rows, count, w, t, stream, a8);
    }
    if (dop) {
        cudaEventRecord(ev[5], stream);
        cudaEventSynchronize(ev[5]);
        float m[5];
        for (int i = 0; i < 5; ++i) { cudaEventElapsedTime(&m[i], ev[i], ev[i + 1]); cudaEventDestroy(ev[i]); }
        cudaEventDestroy(ev[5]);
        t_gt += m[0]; t_cv += m[1]; t_pr += m[2]; t_sc += m[3]; t_nm += m[4];
        if (++gc_cnt % 30 == 0) {
            std::fprintf(stderr, "gdn prof (30L rows=%u): gates=%.2f conv=%.2f prep=%.2f scan/rec=%.2f norm=%.2f total=%.2f ms\n",
                         count, t_gt, t_cv, t_pr, t_sc, t_nm, t_gt+t_cv+t_pr+t_sc+t_nm);
            t_gt = t_cv = t_pr = t_sc = t_nm = 0;
        }
    }
}

std::size_t multi_scratch_bytes() {
    return (std::size_t{kMaxSegments} * 3U * kConvWidth * sizeof(std::uint16_t) + 255U) / 256U * 256U +
           decay_scratch_bytes(kMaxSegments * kConvChunk);
}

void launch_core_multi(const std::uint16_t* input, std::uint64_t input_stride, const Rows& rows, const Segments& segs,
    float* raw_qkv, void* scratch, const Weights& w, const amdmath::Tables& t, cudaStream_t stream, Tuning tuning) {
    check_rows(rows);
    if (segs.n == 0 || segs.n > kMaxSegments) throw std::invalid_argument("qwen_gdn multi: 1..8 segments");
    std::uint32_t total = 0;
    for (std::uint32_t i = 0; i < segs.n; ++i) {
        if (segs.s[i].row != total || segs.s[i].count == 0 || segs.s[i].count > kConvChunk)
            throw std::invalid_argument("qwen_gdn multi: segments must be contiguous from row 0, 1..32 rows each");
        total += segs.s[i].count;
    }
    if (rows.stride % 4U || reinterpret_cast<std::uintptr_t>(rows.qkv) % 16U)
        throw std::invalid_argument("qwen_gdn: qkv rows must be 16-byte aligned");
    // K3 over all rows (row-wise)
    launch_gates(input, input_stride, rows, total, w, t, stream);
    if (raw_qkv)
        check(cudaMemcpy2DAsync(raw_qkv, std::size_t{kConvWidth} * 4U, rows.qkv, rows.stride * 4U, std::size_t{kConvWidth} * 4U, total,
            cudaMemcpyDeviceToDevice, stream), "raw qkv copy");
    // K4 per segment (its conv history)
    auto* boundary = static_cast<std::uint16_t*>(scratch);
    auto* decay = reinterpret_cast<float*>(static_cast<unsigned char*>(scratch) +
        (std::size_t{kMaxSegments} * 3U * kConvWidth * sizeof(std::uint16_t) + 255U) / 256U * 256U);
    conv_prepass_multi_kernel<<<dim3((kConvWidth + 255U) / 256U, segs.n), 256, 0, stream>>>(rows, segs, boundary);
    check(cudaGetLastError(), "conv prepass multi launch");
    conv_multi_kernel<<<dim3(kKeyHeads * 2U + kValueHeads, segs.n), 256, 0, stream>>>(rows, segs, boundary, w.conv, w.qk_l2_epsilon, t);
    check(cudaGetLastError(), "conv multi launch");
    // decay over all rows (row-wise), K5 per segment (its state)
    decay_kernel<<<(total * kValueHeads + 255U) / 256U, 256, 0, stream>>>(rows, total, decay, t);
    check(cudaGetLastError(), "decay launch");
    const auto go = [&](auto kernel, unsigned g) {
        kernel<<<dim3(kValueHeads * (kHeadDim / 32U), segs.n), 32U * g, 0, stream>>>(rows, segs, decay);
    };
    const auto lanes = [&](auto select) {
        switch (tuning.lanes) {
        case 2: go(select(std::integral_constant<unsigned, 2>{}), 2); break;
        case 4: go(select(std::integral_constant<unsigned, 4>{}), 4); break;
        case 8: go(select(std::integral_constant<unsigned, 8>{}), 8); break;
        case 16: go(select(std::integral_constant<unsigned, 16>{}), 16); break;
        default: throw std::invalid_argument("qwen_gdn: lanes must be 2, 4, 8 or 16");
        }
    };
    switch (state_mode(tuning)) {
    case 0: lanes([](auto g) { return recurrence_multi_kernel<decltype(g)::value, RecurrentStateType::f32, false>; }); break;
    case 1: lanes([](auto g) { return recurrence_multi_kernel<decltype(g)::value, RecurrentStateType::f16, false>; }); break;
    case 2: lanes([](auto g) { return recurrence_multi_kernel<decltype(g)::value, RecurrentStateType::f16, true>; }); break;
    case 3: lanes([](auto g) { return recurrence_multi_kernel<decltype(g)::value, RecurrentStateType::bf16, false>; }); break;
    default: lanes([](auto g) { return recurrence_multi_kernel<decltype(g)::value, RecurrentStateType::bf16, true>; }); break;
    }
    check(cudaGetLastError(), "recurrence multi launch");
    // K6 over all rows (row-wise)
    launch_norm(rows, total, w, t, stream, nullptr);
}

void launch_core_split_ref(const std::uint16_t* input, std::uint64_t input_stride, const Rows& rows, std::uint32_t count,
    DevRef<std::uint16_t> conv_state, DevRef<float> state_in, DevRef<float> state_out, float* raw_qkv, void* scratch,
    const Weights& w, const amdmath::Tables& t, cudaStream_t stream, const A8Out* a8, Tuning tuning) {
    if (count >= 1 && count <= 8 && decode_fused_enabled()) {
        check_rows(rows);
        check_aligned(rows);
        launch_decode_core(input, input_stride, rows, count, conv_state, state_in, state_out, raw_qkv, w, t, stream, tuning);
        launch_norm(rows, count, w, t, stream, a8);
        return;
    }
    launch_gates(input, input_stride, rows, count, w, t, stream);
    if (raw_qkv)
        check(cudaMemcpy2DAsync(raw_qkv, std::size_t{kConvWidth} * 4U, rows.qkv, rows.stride * 4U, std::size_t{kConvWidth} * 4U, count,
            cudaMemcpyDeviceToDevice, stream), "raw qkv copy");
    launch_conv_ref(rows, count, conv_state, scratch, w, t, stream);
    launch_recurrence_ref(rows, count, state_in, state_out,
        static_cast<unsigned char*>(scratch) + (conv_scratch_bytes(count) + 255U) / 256U * 256U, t, stream, tuning);
    launch_norm(rows, count, w, t, stream, a8);
}

}  // namespace strix::cuda::qwen_gdn
