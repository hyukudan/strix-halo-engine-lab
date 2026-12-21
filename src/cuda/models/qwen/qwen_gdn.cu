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
#include <stdexcept>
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
// recurrence_dec_kernel launch: the recurrence blocks plus (raw_qkv != nullptr) the conv rollback blocks
void launch_recurrence_dec(const Rows& rows, std::uint32_t count, DevRef<float> state_in, DevRef<float> state_out,
    const float* raw_qkv, const std::uint16_t* before, std::uint16_t* conv_state, const amdmath::Tables& t, cudaStream_t stream,
    Tuning tuning) {
    const auto go = [&](auto kernel, unsigned g) {
        const unsigned rec = kValueHeads * (kHeadDim / 32U), extra = raw_qkv ? (kConvWidth + 32U * g - 1U) / (32U * g) : 0U;
        kernel<<<rec + extra, 32U * g, 0, stream>>>(rows, count, state_in, state_out, t, raw_qkv, before, conv_state);
    };
    switch (tuning.lanes) {
    case 2: go(recurrence_dec_kernel<2>, 2); break;
    case 4: go(recurrence_dec_kernel<4>, 4); break;
    case 8: go(recurrence_dec_kernel<8>, 8); break;
    case 16: go(recurrence_dec_kernel<16>, 16); break;
    default: throw std::invalid_argument("qwen_gdn: lanes must be 2, 4, 8 or 16");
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
// 0 f32 | 1 f16 prefill | 2 f16 per-row | 3 bf16 prefill | 4 bf16 per-row (round_each_row is meaningless for f32: same code)
unsigned state_mode(const Tuning& tuning) {
    switch (tuning.state_type) {
    case RecurrentStateType::f32: return 0;
    case RecurrentStateType::f16: return tuning.round_each_row ? 2U : 1U;
    case RecurrentStateType::bf16: return tuning.round_each_row ? 4U : 3U;
    }
    throw std::invalid_argument("qwen_gdn: unknown recurrent state type");
}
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
    // PROVISIONAL decline for 16-bit state: fused staging reads/writes f32 state directly
    // through recurrence_dec_kernel (src/cuda/models/qwen/qwen_gdn.cu:554); use the typed split path.
    if (decode_fused_enabled() && keep && tuning.state_type == RecurrentStateType::f32) {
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

__global__ void __launch_bounds__(128) chunk_prep_qwen_kernel(Rows rows, float* __restrict__ ws, std::uint32_t count) {
    __shared__ float ks[C][D + 1], qs[C][D + 1], vs[C][D];
    __shared__ float A[C][C], T[C][C + 1];
    __shared__ float G[C], beta[C], kb[C];
    const std::uint32_t c = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const std::uint32_t kh = h % kKeyHeads;
#pragma unroll 4
    for (int i = 0; i < C; ++i) {
        const std::uint32_t r = c * C + i;
        float q = 0.f, k = 0.f, v = 0.f;
        if (r < count) {
            const float* qkv = rows.qkv + static_cast<std::size_t>(r) * rows.stride;
            q = qkv[kh * D + t];
            k = qkv[kKeyWidth + kh * D + t];
            v = qkv[2U * kKeyWidth + h * D + t];
        }
        qs[i][t] = q; ks[i][t] = k; vs[i][t] = v;
    }
    if (t < C) {
        const std::uint32_t r = c * C + t;
        float g = 0.f, b = 0.f;
        if (r < count) {
            g = rows.gate[static_cast<std::size_t>(r) * rows.stride + h];
            b = rows.beta[static_cast<std::size_t>(r) * rows.stride + h];
        }
        G[t] = g; beta[t] = b;
    }
    __syncthreads();
    if (t == 0) {
        float s = 0.f;
        for (int i = 0; i < C; ++i) G[i] = s = s + G[i];
    }
    __syncthreads();
    float* blk = ws + gc::block_offset(c, h, kValueHeads);
    {
        const int i = static_cast<int>(t >> 3), j0 = static_cast<int>(t & 7) * 2;
        float kk0 = 0.f, kk1 = 0.f, qk0 = 0.f, qk1 = 0.f;
#pragma unroll 8
        for (int e = 0; e < D; ++e) {
            const float ki = ks[i][e], qi = qs[i][e], a0 = ks[j0][e], a1 = ks[j0 + 1][e];
            kk0 = fmaf(ki, a0, kk0); kk1 = fmaf(ki, a1, kk1);
            qk0 = fmaf(qi, a0, qk0); qk1 = fmaf(qi, a1, qk1);
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int j = j0 + q;
            const float dec = j <= i ? expf(G[i] - G[j]) : 0.f;
            A[i][j] = j < i ? beta[i] * dec * (q ? kk1 : kk0) : 0.f;
            blk[L::pt + static_cast<std::size_t>(j) * C + i] = dec * (q ? qk1 : qk0);
        }
    }
    if (t < C) kb[t] = beta[t] * expf(G[t]);
    __syncthreads();
    if (t < 32) {
        for (int i = 0; i < C; ++i) {
            if (t < C) {
                float s = t == static_cast<std::uint32_t>(i) ? 1.f : 0.f;
                for (int j = 0; j < i; ++j) s = fmaf(-A[i][j], T[j][t], s);
                T[i][t] = s;
            }
            __syncwarp();
        }
    }
    __syncthreads();
    float wcol[C];
#pragma unroll
    for (int i = 0; i < C; ++i) {
        float w = 0.f, u = 0.f;
        for (int j = 0; j <= i; ++j) {
            const float tij = T[i][j];
            w = fmaf(tij * kb[j], ks[j][t], w);
            u = fmaf(tij * beta[j], vs[j][t], u);
        }
        wcol[i] = w;
        blk[L::u + static_cast<std::size_t>(i) * D + t] = u;
    }
    float4* wt = reinterpret_cast<float4*>(blk + L::wt + static_cast<std::size_t>(t) * C);
#pragma unroll
    for (int q = 0; q < C / 4; ++q) wt[q] = make_float4(wcol[4 * q], wcol[4 * q + 1], wcol[4 * q + 2], wcol[4 * q + 3]);
    if (t < C) blk[L::g + t] = G[t];
}

__global__ void __launch_bounds__(128) chunk_scan_tc_qwen_kernel(Rows rows, const float* __restrict__ ws,
    const float* __restrict__ state_in, float* __restrict__ state_out, std::uint32_t count) {
    extern __shared__ __align__(16) float smem[];
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5, g = lane >> 2, tq = lane & 3;
    const std::uint32_t h = blockIdx.x, kh = h % kKeyHeads, nch = gc::chunks(count);
    const int c0 = static_cast<int>(blockIdx.y * tcs::kCtaCols);
    const int vw = static_cast<int>(warp * static_cast<int>(tcs::kVCols));
    const float* s_in = state_in + static_cast<std::size_t>(h) * D * D;
    float* s_out = state_out + static_cast<std::size_t>(h) * D * D;

    auto load = [&](std::uint32_t c, float* st) {
        const float* blk = ws + gc::block_offset(c, h, kValueHeads);
        for (int n = t; n < D * 4; n += 128) {
            const int k = n >> 2, f = (n & 3) * 4;
            cp16z(st + SWT + k * WTS + f, blk + L::wt + k * C + f, true);
        }
        for (int n = t; n < C * (D / 4); n += 128) {
            const int i = n >> 5, f = (n & 31) * 4;
            const std::uint32_t r = c * C + static_cast<std::uint32_t>(i);
            const bool in = r < count;
            const float* qkv = rows.qkv + static_cast<std::size_t>(in ? r : 0u) * rows.stride;
            cp16z(st + SQ + i * QS + f, qkv + kh * D + f, in);
            cp16z(st + SK + i * KS + f, qkv + kKeyWidth + kh * D + f, in);
        }
        for (int n = t; n < C * 16; n += 128) {
            const int i = n >> 4, f = (n & 15) * 4;
            cp16z(st + SU + i * US + f, blk + L::u + i * D + c0 + f, true);
        }
        if (t < C * 4) cp16z(st + SPT + (t >> 2) * PTS + (t & 3) * 4, blk + L::pt + (t >> 2) * C + (t & 3) * 4, true);
        if (t < C / 4) cp16z(st + SG + t * 4, blk + L::g + t * 4, true);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[D / 8][4];
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            acc[nt][e] = s_in[static_cast<std::size_t>(8 * nt + tcs::c_col(lane, e)) * D + c0 + vw + tcs::c_row(lane, e)];
    load(0, smem);
    for (std::uint32_t c = 0; c < nch; ++c) {
        const float* st = smem + static_cast<int>(c & 1u) * SFL;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (c + 1 < nch) load(c + 1, smem + static_cast<int>((c + 1) & 1u) * SFL);

        float x[2][4] = {}, y[2][4] = {}, xs[2][4] = {}, ys[2][4] = {};
#pragma unroll
        for (int nt = 0; nt < D / 8; ++nt) {
            std::uint32_t ah[4], al[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const Tf32Pair s = split_tf32(acc[nt][tcs::a_from_c(e)]);
                ah[e] = s.hi; al[e] = s.lo;
            }
            const int k0 = 8 * nt + 2 * tq;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int i = 8 * ni + g;
                mma_tf32x3_apart(x[ni], xs[ni], ah, al, split_tf32(st[SWT + k0 * WTS + i]), split_tf32(st[SWT + (k0 + 1) * WTS + i]));
                const float2 qq = *reinterpret_cast<const float2*>(st + SQ + i * QS + k0);
                mma_tf32x3_apart(y[ni], ys[ni], ah, al, split_tf32(qq.x), split_tf32(qq.y));
            }
        }
        float u[2][4], o[2][4];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = 8 * ni + tcs::c_col(lane, e);
                u[ni][e] = st[SU + i * US + vw + tcs::c_row(lane, e)] - (x[ni][e] + xs[ni][e]);
                o[ni][e] = expf(st[SG + i]) * (y[ni][e] + ys[ni][e]);
            }
#pragma unroll
        for (int kj = 0; kj < 2; ++kj) {
            std::uint32_t ah[4], al[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const Tf32Pair s = split_tf32(u[kj][tcs::a_from_c(e)]);
                ah[e] = s.hi; al[e] = s.lo;
            }
            const int j0 = 8 * kj + 2 * tq;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int i = 8 * ni + g;
                mma_tf32x3(o[ni], ah, al, split_tf32(st[SPT + j0 * PTS + i]), split_tf32(st[SPT + (j0 + 1) * PTS + i]));
            }
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const std::uint32_t r = c * C + static_cast<std::uint32_t>(8 * ni + tcs::c_col(lane, e));
                if (r < count) rows.core[static_cast<std::size_t>(r) * rows.stride + h * D + static_cast<std::uint32_t>(c0 + vw + tcs::c_row(lane, e))] = o[ni][e];
            }
        const float glast = st[SG + C - 1], dlast = expf(glast);
        std::uint32_t uh[2][4], ul[2][4];
#pragma unroll
        for (int kj = 0; kj < 2; ++kj) {
#pragma unroll
            for (int e = 0; e < 4; ++e) u[kj][e] *= expf(glast - st[SG + 8 * kj + tcs::c_col(lane, e)]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const Tf32Pair s = split_tf32(u[kj][tcs::a_from_c(e)]);
                uh[kj][e] = s.hi; ul[kj][e] = s.lo;
            }
        }
#pragma unroll
        for (int nt = 0; nt < D / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[nt][e] *= dlast;
            const int kk = 8 * nt + g;
#pragma unroll
            for (int kj = 0; kj < 2; ++kj) {
                const int j0 = 8 * kj + 2 * tq;
                mma_tf32x3(acc[nt], uh[kj], ul[kj], split_tf32(st[SK + j0 * KS + kk]), split_tf32(st[SK + (j0 + 1) * KS + kk]));
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            s_out[static_cast<std::size_t>(8 * nt + tcs::c_col(lane, e)) * D + c0 + vw + tcs::c_row(lane, e)] = acc[nt][e];
}

// Fast single-TF32 chunk scan with kCtaCols=32 (2 warps/CTA -> 128 CTAs on 188 SMs for 32 heads, 3x fewer MMAs than split-TF32).
__global__ void __launch_bounds__(64) chunk_scan_tf32_fast_kernel(Rows rows, const float* __restrict__ ws,
    const float* __restrict__ state_in, float* __restrict__ state_out, std::uint32_t count) {
    extern __shared__ __align__(16) float smem[];
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5, g = lane >> 2, tq = lane & 3;
    const std::uint32_t h = blockIdx.x, kh = h % kKeyHeads, nch = gc::chunks(count);
    const int c0 = static_cast<int>(blockIdx.y * 32U);
    const int vw = static_cast<int>(warp * 16);
    const float* s_in = state_in + static_cast<std::size_t>(h) * D * D;
    float* s_out = state_out + static_cast<std::size_t>(h) * D * D;

    auto load = [&](std::uint32_t c, float* st) {
        const float* blk = ws + gc::block_offset(c, h, kValueHeads);
        for (int n = t; n < D * 4; n += 64) {
            const int k = n >> 2, f = (n & 3) * 4;
            cp16z(st + SWT + k * WTS + f, blk + L::wt + k * C + f, true);
        }
        for (int n = t; n < C * (D / 4); n += 64) {
            const int i = n >> 5, f = (n & 31) * 4;
            const std::uint32_t r = c * C + static_cast<std::uint32_t>(i);
            const bool in = r < count;
            const float* qkv = rows.qkv + static_cast<std::size_t>(in ? r : 0u) * rows.stride;
            cp16z(st + SQ + i * QS + f, qkv + kh * D + f, in);
            cp16z(st + SK + i * KS + f, qkv + kKeyWidth + kh * D + f, in);
        }
        for (int n = t; n < C * 8; n += 64) {
            const int i = n >> 3, f = (n & 7) * 4;
            cp16z(st + SU + i * US + f, blk + L::u + i * D + c0 + f, true);
        }
        if (t < C * 4) cp16z(st + SPT + (t >> 2) * PTS + (t & 3) * 4, blk + L::pt + (t >> 2) * C + (t & 3) * 4, true);
        if (t < C / 4) cp16z(st + SG + t * 4, blk + L::g + t * 4, true);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[D / 8][4];
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            acc[nt][e] = s_in[static_cast<std::size_t>(8 * nt + tcs::c_col(lane, e)) * D + c0 + vw + tcs::c_row(lane, e)];
    load(0, smem);
    for (std::uint32_t c = 0; c < nch; ++c) {
        const float* st = smem + static_cast<int>(c & 1u) * SFL;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (c + 1 < nch) load(c + 1, smem + static_cast<int>((c + 1) & 1u) * SFL);

        float x[2][4] = {}, y[2][4] = {};
#pragma unroll
        for (int nt = 0; nt < D / 8; ++nt) {
            std::uint32_t ah[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) ah[e] = to_tf32(acc[nt][tcs::a_from_c(e)]);
            const int k0 = 8 * nt + 2 * tq;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int i = 8 * ni + g;
                mma_tf32(x[ni], ah, to_tf32(st[SWT + k0 * WTS + i]), to_tf32(st[SWT + (k0 + 1) * WTS + i]));
                const float2 qq = *reinterpret_cast<const float2*>(st + SQ + i * QS + k0);
                mma_tf32(y[ni], ah, to_tf32(qq.x), to_tf32(qq.y));
            }
        }
        float u[2][4], o[2][4];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = 8 * ni + tcs::c_col(lane, e);
                u[ni][e] = st[SU + i * US + vw + tcs::c_row(lane, e)] - x[ni][e];
                o[ni][e] = __expf(st[SG + i]) * y[ni][e];
            }
#pragma unroll
        for (int kj = 0; kj < 2; ++kj) {
            std::uint32_t ah[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) ah[e] = to_tf32(u[kj][tcs::a_from_c(e)]);
            const int j0 = 8 * kj + 2 * tq;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int i = 8 * ni + g;
                mma_tf32(o[ni], ah, to_tf32(st[SPT + j0 * PTS + i]), to_tf32(st[SPT + (j0 + 1) * PTS + i]));
            }
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const std::uint32_t r = c * C + static_cast<std::uint32_t>(8 * ni + tcs::c_col(lane, e));
                if (r < count) rows.core[static_cast<std::size_t>(r) * rows.stride + h * D + static_cast<std::uint32_t>(c0 + vw + tcs::c_row(lane, e))] = o[ni][e];
            }
        const float glast = st[SG + C - 1], dlast = __expf(glast);
        std::uint32_t uh[2][4];
#pragma unroll
        for (int kj = 0; kj < 2; ++kj) {
#pragma unroll
            for (int e = 0; e < 4; ++e) u[kj][e] *= __expf(glast - st[SG + 8 * kj + tcs::c_col(lane, e)]);
#pragma unroll
            for (int e = 0; e < 4; ++e) uh[kj][e] = to_tf32(u[kj][tcs::a_from_c(e)]);
        }
#pragma unroll
        for (int nt = 0; nt < D / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[nt][e] *= dlast;
            const int kk = 8 * nt + g;
#pragma unroll
            for (int kj = 0; kj < 2; ++kj) {
                const int j0 = 8 * kj + 2 * tq;
                mma_tf32(acc[nt], uh[kj], to_tf32(st[SK + j0 * KS + kk]), to_tf32(st[SK + (j0 + 1) * KS + kk]));
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            s_out[static_cast<std::size_t>(8 * nt + tcs::c_col(lane, e)) * D + c0 + vw + tcs::c_row(lane, e)] = acc[nt][e];
}

// Fast conv kernel: avoids 52 MB random bit-table gather in amd_expf/amd_rsqrtf during prefill.
__global__ __launch_bounds__(256) void conv_fast_kernel(Rows rows, std::uint32_t count, const std::uint16_t* __restrict__ boundary,
    const float* __restrict__ conv_w, float epsilon) {
    __shared__ std::uint16_t raw[kConvChunk + 3U][kHeadDim];
    const unsigned thread = threadIdx.x, lane = thread % 32U, wave = thread / 32U;
    const unsigned block = blockIdx.x, chunk = blockIdx.y, base = block * kHeadDim, first = chunk * kConvChunk;
    const bool is_qk = block < kKeyHeads * 2U, is_key = is_qk && block >= kKeyHeads;
    for (unsigned i = thread; i < (kConvChunk + 3U) * kHeadDim; i += 256U) {
        const unsigned rr = i / kHeadDim, c = i % kHeadDim;
        if (rr < 3U) raw[rr][c] = boundary[(static_cast<std::uint64_t>(chunk) * 3U + rr) * kConvWidth + base + c];
        else if (first + rr - 3U < count)
            raw[rr][c] = float_to_bf16(rows.qkv[static_cast<std::uint64_t>(first + rr - 3U) * rows.stride + base + c]);
    }
    float weight[4][kConvKernel];
#pragma unroll
    for (unsigned part = 0; part < 4U; ++part)
#pragma unroll
        for (unsigned i = 0; i < kConvKernel; ++i)
            weight[part][i] = conv_w[static_cast<std::uint64_t>(base + part * 32U + lane) * kConvKernel + i];
    const float q_scale = is_key ? 1.0F : rsqrtf(static_cast<float>(kHeadDim));
    __syncthreads();
    for (unsigned local = wave; local < kConvChunk && first + local < count; local += 8U) {
        float value[4], square[4];
#pragma unroll
        for (unsigned part = 0; part < 4U; ++part) {
            const unsigned channel = part * 32U + lane;
            float sum = fmaf(bf16_to_float(raw[local][channel]), weight[part][0], 0.0F);
#pragma unroll
            for (unsigned i = 1; i < kConvKernel; ++i) sum = fmaf(bf16_to_float(raw[local + i][channel]), weight[part][i], sum);
            const float silu = sum / (1.0F + __expf(-sum));
            value[part] = round_bf16(silu);
            square[part] = value[part] * value[part];
        }
        if (is_qk) {
            const float inverse = rsqrtf(key_sum(square) + epsilon);
#pragma unroll
            for (unsigned part = 0; part < 4U; ++part) value[part] = (value[part] * inverse) * q_scale;
        }
        float* out = rows.qkv + static_cast<std::uint64_t>(first + local) * rows.stride + base + lane;
#pragma unroll
        for (unsigned part = 0; part < 4U; ++part) out[part * 32U] = value[part];
    }
}

// Fast single-pass gates kernel: stages 8 rows of BF16 input ONCE into smem (32 KB) and computes ALL 64 heads (32 beta + 32 alpha)
// in 1 CTA per 8 rows — cuts global input traffic by 16x vs H=4!
template <unsigned R>
__global__ __launch_bounds__(256) void gates_fast_all_kernel(const std::uint16_t* __restrict__ input, std::uint64_t input_stride,
    Rows rows, std::uint32_t count, const float* __restrict__ beta_w, const float* __restrict__ alpha_w,
    const float* __restrict__ dt, const float* __restrict__ a) {
    __shared__ __align__(16) std::uint16_t xs[R][kHidden];
    const unsigned tid = threadIdx.x, lane = tid & 31U, warp = tid >> 5U;
    const unsigned first = blockIdx.x * R;
    const unsigned vec_total = R * (kHidden / 8U);
    for (unsigned i = tid; i < vec_total; i += 256U) {
        const unsigned r = i / (kHidden / 8U), c8 = i % (kHidden / 8U);
        const uint4 v = (first + r < count)
            ? reinterpret_cast<const uint4*>(input + static_cast<std::uint64_t>(first + r) * input_stride)[c8]
            : make_uint4(0U, 0U, 0U, 0U);
        reinterpret_cast<uint4*>(xs[r])[c8] = v;
    }
    __syncthreads();
    // 8 warps process 64 outputs (32 beta + 32 alpha): 8 outputs per warp, float4 weight loads!
    for (unsigned out_idx = warp; out_idx < kValueHeads * 2U; out_idx += 8U) {
        const bool alpha = out_idx >= kValueHeads;
        const unsigned h = alpha ? (out_idx - kValueHeads) : out_idx;
        const float* wrow = (alpha ? alpha_w : beta_w) + static_cast<std::uint64_t>(h) * kHidden;
        float sum[R]{};
        for (unsigned f4 = lane; f4 < kHidden / 4U; f4 += 32U) {
            const float4 w = reinterpret_cast<const float4*>(wrow)[f4];
#pragma unroll
            for (unsigned r = 0; r < R; ++r) {
                const uint2 xv = reinterpret_cast<const uint2*>(xs[r])[f4];
                const float x0 = __uint_as_float((xv.x & 0xffffU) << 16U);
                const float x1 = __uint_as_float(xv.x & 0xffff0000U);
                const float x2 = __uint_as_float((xv.y & 0xffffU) << 16U);
                const float x3 = __uint_as_float(xv.y & 0xffff0000U);
                sum[r] = fmaf(x0, w.x, fmaf(x1, w.y, fmaf(x2, w.z, fmaf(x3, w.w, sum[r]))));
            }
        }
#pragma unroll
        for (unsigned r = 0; r < R; ++r) {
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) sum[r] += __shfl_xor_sync(kFull, sum[r], d);
        }
        if (lane < R && first + lane < count) {
            const float raw = round_bf16(sum[lane]);
            const std::uint64_t offset = static_cast<std::uint64_t>(first + lane) * rows.stride + h;
            if (alpha) {
                const float biased = raw + dt[h];
                float sp;
                if (biased > 20.0F) sp = biased;
                else {
                    const float e = __expf(biased);
                    sp = biased < -20.0F ? e : log1pf(e);
                }
                rows.gate[offset] = a[h] * sp;
            } else {
                rows.beta[offset] = round_bf16(1.0F / (1.0F + __expf(-raw)));
            }
        }
    }
}

// Fast norm kernel: float4 vectorized loads/stores + hardware rsqrtf / __expf, zero 52 MB bit-table gathers.
__global__ __launch_bounds__(256) void norm_fast_kernel(Rows rows, std::uint32_t count, const float* __restrict__ norm_w,
    float epsilon) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned item = blockIdx.x * 8U + (threadIdx.x >> 5U);
    if (item >= count * kValueHeads) return;
    const unsigned row = item / kValueHeads, head = item % kValueHeads;
    const std::uint64_t base = static_cast<std::uint64_t>(row) * rows.stride + head * kHeadDim;
    const float4 v4 = reinterpret_cast<const float4*>(rows.core + base)[lane];
    const float4 z4 = reinterpret_cast<const float4*>(rows.z + base)[lane];
    const float4 w4 = reinterpret_cast<const float4*>(norm_w)[lane];
    float sq = v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w;
#pragma unroll
    for (int d = 16; d; d >>= 1) sq += __shfl_xor_sync(kFull, sq, d);
    const float inv = rsqrtf(sq * (1.0F / static_cast<float>(kHeadDim)) + epsilon);
    float4 o4;
    o4.x = (v4.x * inv) * w4.x / (1.0F + __expf(-z4.x));
    o4.y = (v4.y * inv) * w4.y / (1.0F + __expf(-z4.y));
    o4.z = (v4.z * inv) * w4.z / (1.0F + __expf(-z4.z));
    o4.w = (v4.w * inv) * w4.w / (1.0F + __expf(-z4.w));
    reinterpret_cast<float4*>(rows.core + base)[lane] = o4;
}

// Vectorized conv_fast_kernel (float4 loads/stores of rows.qkv).
__global__ __launch_bounds__(256, 2) void conv_fast_vec_kernel(Rows rows, std::uint32_t count, const std::uint16_t* __restrict__ boundary,
    const float* __restrict__ conv_w, float epsilon) {
    __shared__ float raw[kConvChunk + 3U][kHeadDim];
    const unsigned thread = threadIdx.x, lane = thread & 31U, wave = thread >> 5U;
    const unsigned block = blockIdx.x, chunk = blockIdx.y, base = block * kHeadDim, first = chunk * kConvChunk;
    const bool is_qk = block < kKeyHeads * 2U, is_key = is_qk && block >= kKeyHeads;
    // Load boundary (3 rows x 128 BF16) + chunk rows (32 rows x 128 FP32) via float4
    for (unsigned i = thread; i < 3U * kHeadDim; i += 256U) {
        const unsigned rr = i / kHeadDim, c = i % kHeadDim;
        raw[rr][c] = bf16_to_float(boundary[(static_cast<std::uint64_t>(chunk) * 3U + rr) * kConvWidth + base + c]);
    }
    for (unsigned i = thread; i < kConvChunk * (kHeadDim / 4U); i += 256U) {
        const unsigned rr = i >> 5U, c4 = i & 31U;
        if (first + rr < count) {
            const float4 v = reinterpret_cast<const float4*>(rows.qkv + static_cast<std::uint64_t>(first + rr) * rows.stride + base)[c4];
            raw[rr + 3U][c4 * 4U + 0U] = bf16_to_float(float_to_bf16(v.x));
            raw[rr + 3U][c4 * 4U + 1U] = bf16_to_float(float_to_bf16(v.y));
            raw[rr + 3U][c4 * 4U + 2U] = bf16_to_float(float_to_bf16(v.z));
            raw[rr + 3U][c4 * 4U + 3U] = bf16_to_float(float_to_bf16(v.w));
        }
    }
    float4 w[kConvKernel];
#pragma unroll
    for (unsigned i = 0; i < kConvKernel; ++i) {
        const unsigned ch = base + lane * 4U;
        w[i] = make_float4(conv_w[static_cast<std::uint64_t>(ch + 0U) * kConvKernel + i],
                           conv_w[static_cast<std::uint64_t>(ch + 1U) * kConvKernel + i],
                           conv_w[static_cast<std::uint64_t>(ch + 2U) * kConvKernel + i],
                           conv_w[static_cast<std::uint64_t>(ch + 3U) * kConvKernel + i]);
    }
    const float q_scale = is_key ? 1.0F : rsqrtf(static_cast<float>(kHeadDim));
    __syncthreads();
    for (unsigned local = wave; local < kConvChunk && first + local < count; local += 8U) {
        const unsigned c0 = lane * 4U;
        float4 s = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
        for (unsigned i = 0; i < kConvKernel; ++i) {
            const float4 x = *reinterpret_cast<const float4*>(&raw[local + i][c0]);
            s.x = fmaf(x.x, w[i].x, s.x);
            s.y = fmaf(x.y, w[i].y, s.y);
            s.z = fmaf(x.z, w[i].z, s.z);
            s.w = fmaf(x.w, w[i].w, s.w);
        }
        s.x = round_bf16(s.x / (1.0F + __expf(-s.x)));
        s.y = round_bf16(s.y / (1.0F + __expf(-s.y)));
        s.z = round_bf16(s.z / (1.0F + __expf(-s.z)));
        s.w = round_bf16(s.w / (1.0F + __expf(-s.w)));
        if (is_qk) {
            float sq = s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
#pragma unroll
            for (int d = 16; d; d >>= 1) sq += __shfl_xor_sync(kFull, sq, d);
            const float sc = rsqrtf(sq + epsilon) * q_scale;
            s.x *= sc; s.y *= sc; s.z *= sc; s.w *= sc;
        }
        reinterpret_cast<float4*>(rows.qkv + static_cast<std::uint64_t>(first + local) * rows.stride + base)[lane] = s;
    }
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

__global__ void __launch_bounds__(128) chunk_prep_bf16_kernel(
    Rows rows, std::uint16_t* __restrict__ ws, std::uint16_t* __restrict__ qk_ws, std::uint32_t count) {
    __shared__ __align__(16) std::uint16_t qs[C][kWS], ks[C][kWS], vs[C][kWS];
    __shared__ __align__(16) float A[C][C], T[C][C + 1];
    __shared__ __align__(16) std::uint16_t Ts[C][kPS];
    __shared__ float G[C], beta[C], kb[C];
    const std::uint32_t c = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const std::uint32_t warp = tid >> 5U, lane = tid & 31U, g = lane >> 2U, tq = lane & 3U;
    const std::uint32_t kh = h % kKeyHeads;

    // Vectorized float4 load of 16 rows x 128 floats -> BF16 smem (128 threads x 16 float4s -> 4 iterations)
    for (int idx = static_cast<int>(tid); idx < C * (D / 4); idx += 128) {
        const int i = idx >> 5, f = (idx & 31) * 4;
        const std::uint32_t r = c * C + static_cast<std::uint32_t>(i);
        float4 qv = make_float4(0, 0, 0, 0), kv = make_float4(0, 0, 0, 0), vv = make_float4(0, 0, 0, 0);
        if (r < count) {
            const float* qkv = rows.qkv + static_cast<std::size_t>(r) * rows.stride;
            qv = *reinterpret_cast<const float4*>(qkv + kh * D + f);
            kv = *reinterpret_cast<const float4*>(qkv + kKeyWidth + kh * D + f);
            vv = *reinterpret_cast<const float4*>(qkv + 2U * kKeyWidth + h * D + f);
        }
        *reinterpret_cast<unsigned*>(&qs[i][f]) = pack_bf16(qv.x, qv.y);
        *reinterpret_cast<unsigned*>(&qs[i][f + 2]) = pack_bf16(qv.z, qv.w);
        *reinterpret_cast<unsigned*>(&ks[i][f]) = pack_bf16(kv.x, kv.y);
        *reinterpret_cast<unsigned*>(&ks[i][f + 2]) = pack_bf16(kv.z, kv.w);
        *reinterpret_cast<unsigned*>(&vs[i][f]) = pack_bf16(vv.x, vv.y);
        *reinterpret_cast<unsigned*>(&vs[i][f + 2]) = pack_bf16(vv.z, vv.w);
        if (qk_ws && h < kKeyHeads) {
            std::uint16_t* qkb = qk_ws + (static_cast<std::size_t>(c) * kKeyHeads + h) * kQkHalfs;
            *reinterpret_cast<unsigned*>(qkb + i * D + f) = pack_bf16(qv.x, qv.y);
            *reinterpret_cast<unsigned*>(qkb + i * D + f + 2) = pack_bf16(qv.z, qv.w);
            *reinterpret_cast<unsigned*>(qkb + C * D + i * D + f) = pack_bf16(kv.x, kv.y);
            *reinterpret_cast<unsigned*>(qkb + C * D + i * D + f + 2) = pack_bf16(kv.z, kv.w);
        }
    }
    if (tid < C) {
        const std::uint32_t r = c * C + tid;
        G[tid] = r < count ? rows.gate[static_cast<std::size_t>(r) * rows.stride + h] : 0.0F;
        beta[tid] = r < count ? rows.beta[static_cast<std::size_t>(r) * rows.stride + h] : 0.0F;
    }
    __syncthreads();
    if (tid == 0) {
        float s = 0.0F;
        for (int i = 0; i < C; ++i) G[i] = s = s + G[i];
    }
    __syncthreads();
    if (tid < C) kb[tid] = beta[tid] * __expf(G[tid]);

    std::uint16_t* blk = ws + (static_cast<std::size_t>(c) * kValueHeads + h) * kBlkHalfs;
    std::uint16_t* out_w = blk;
    std::uint16_t* out_u = blk + kBlkW;
    std::uint16_t* out_p = out_u + kBlkU;
    float* out_g = reinterpret_cast<float*>(out_p + kBlkP);

    // Warp 0: KK^T [16x16] via mma.m16n8k16; Warp 1: QK^T [16x16] via mma.m16n8k16.
    if (warp < 2U) {
        const std::uint16_t (*lhs)[kWS] = (warp == 0U) ? ks : qs;
        float acc[2][4]{};
#pragma unroll
        for (int k0 = 0; k0 < D; k0 += 16) {
            unsigned a[4];
            a[0] = *reinterpret_cast<const unsigned*>(&lhs[g][k0 + 2 * tq]);
            a[1] = *reinterpret_cast<const unsigned*>(&lhs[g + 8][k0 + 2 * tq]);
            a[2] = *reinterpret_cast<const unsigned*>(&lhs[g][k0 + 2 * tq + 8]);
            a[3] = *reinterpret_cast<const unsigned*>(&lhs[g + 8][k0 + 2 * tq + 8]);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int j = n * 8 + static_cast<int>(g);
                const unsigned b0 = *reinterpret_cast<const unsigned*>(&ks[j][k0 + 2 * tq]);
                const unsigned b1 = *reinterpret_cast<const unsigned*>(&ks[j][k0 + 2 * tq + 8]);
                mma_bf16(acc[n], a, b0, b1);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int j0 = n * 8 + static_cast<int>(tq) * 2;
            const int r0 = static_cast<int>(g), r1 = r0 + 8;
            if (warp == 0U) {
                A[r0][j0]     = (j0 < r0) ? beta[r0] * __expf(G[r0] - G[j0]) * acc[n][0] : 0.0F;
                A[r0][j0 + 1] = (j0 + 1 < r0) ? beta[r0] * __expf(G[r0] - G[j0 + 1]) * acc[n][1] : 0.0F;
                A[r1][j0]     = (j0 < r1) ? beta[r1] * __expf(G[r1] - G[j0]) * acc[n][2] : 0.0F;
                A[r1][j0 + 1] = (j0 + 1 < r1) ? beta[r1] * __expf(G[r1] - G[j0 + 1]) * acc[n][3] : 0.0F;
            } else {
                const float p00 = (j0 <= r0) ? __expf(G[r0] - G[j0]) * acc[n][0] : 0.0F;
                const float p01 = (j0 + 1 <= r0) ? __expf(G[r0] - G[j0 + 1]) * acc[n][1] : 0.0F;
                const float p10 = (j0 <= r1) ? __expf(G[r1] - G[j0]) * acc[n][2] : 0.0F;
                const float p11 = (j0 + 1 <= r1) ? __expf(G[r1] - G[j0 + 1]) * acc[n][3] : 0.0F;
                *reinterpret_cast<unsigned*>(out_p + r0 * C + j0) = pack_bf16(p00, p01);
                *reinterpret_cast<unsigned*>(out_p + r1 * C + j0) = pack_bf16(p10, p11);
            }
        }
    }
    __syncthreads();
    if (warp == 0U) {
        for (int i = 0; i < C; ++i) {
            if (lane < C) {
                float s = (static_cast<int>(lane) == i) ? 1.0F : 0.0F;
                for (int j = 0; j < i; ++j) s = fmaf(-A[i][j], T[j][lane], s);
                T[i][lane] = s;
            }
            __syncwarp();
        }
    }
    __syncthreads();
    // Pre-scale T for W (Ts) and V in smem -> compute W = T_kb @ K and U = T_beta @ V on 4 warps via mma.m16n8k16
    for (int idx = static_cast<int>(tid); idx < C * C; idx += 128) {
        const int i = idx >> 4, j = idx & 15;
        const float tij = (j <= i) ? T[i][j] : 0.0F;
        A[i][j] = tij * kb[j];  // reuse A for T_kb
        T[i][j] = tij * beta[j];
    }
    __syncthreads();
    // Pack T_kb into Ts (BF16) and run W, then T_beta into Ts and run U (4 warps x 32 cols = 128 cols!)
    if (tid < C * (C / 2)) {
        const int i = static_cast<int>(tid >> 3U), j2 = static_cast<int>(tid & 7U) * 2;
        *reinterpret_cast<unsigned*>(&Ts[i][j2]) = pack_bf16(A[i][j2], A[i][j2 + 1]);
    }
    __syncthreads();
    {
        unsigned ta[4];
        ta[0] = *reinterpret_cast<const unsigned*>(&Ts[g][2 * tq]);
        ta[1] = *reinterpret_cast<const unsigned*>(&Ts[g + 8][2 * tq]);
        ta[2] = *reinterpret_cast<const unsigned*>(&Ts[g][2 * tq + 8]);
        ta[3] = *reinterpret_cast<const unsigned*>(&Ts[g + 8][2 * tq + 8]);
        const int col0 = static_cast<int>(warp) * 32;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float acc[4]{};
            const int dcol = col0 + n * 8 + static_cast<int>(g);
            const unsigned b0 = pack_bf16(__uint_as_float(static_cast<unsigned>(ks[2 * tq][dcol]) << 16U),
                                          __uint_as_float(static_cast<unsigned>(ks[2 * tq + 1][dcol]) << 16U));
            const unsigned b1 = pack_bf16(__uint_as_float(static_cast<unsigned>(ks[2 * tq + 8][dcol]) << 16U),
                                          __uint_as_float(static_cast<unsigned>(ks[2 * tq + 9][dcol]) << 16U));
            mma_bf16(acc, ta, b0, b1);
            const int dc = col0 + n * 8 + static_cast<int>(tq) * 2;
            *reinterpret_cast<unsigned*>(out_w + g * D + dc) = pack_bf16(acc[0], acc[1]);
            *reinterpret_cast<unsigned*>(out_w + (g + 8) * D + dc) = pack_bf16(acc[2], acc[3]);
        }
    }
    __syncthreads();
    if (tid < C * (C / 2)) {
        const int i = static_cast<int>(tid >> 3U), j2 = static_cast<int>(tid & 7U) * 2;
        *reinterpret_cast<unsigned*>(&Ts[i][j2]) = pack_bf16(T[i][j2], T[i][j2 + 1]);
    }
    __syncthreads();
    {
        unsigned ta[4];
        ta[0] = *reinterpret_cast<const unsigned*>(&Ts[g][2 * tq]);
        ta[1] = *reinterpret_cast<const unsigned*>(&Ts[g + 8][2 * tq]);
        ta[2] = *reinterpret_cast<const unsigned*>(&Ts[g][2 * tq + 8]);
        ta[3] = *reinterpret_cast<const unsigned*>(&Ts[g + 8][2 * tq + 8]);
        const int col0 = static_cast<int>(warp) * 32;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float acc[4]{};
            const int dcol = col0 + n * 8 + static_cast<int>(g);
            const unsigned b0 = pack_bf16(__uint_as_float(static_cast<unsigned>(vs[2 * tq][dcol]) << 16U),
                                          __uint_as_float(static_cast<unsigned>(vs[2 * tq + 1][dcol]) << 16U));
            const unsigned b1 = pack_bf16(__uint_as_float(static_cast<unsigned>(vs[2 * tq + 8][dcol]) << 16U),
                                          __uint_as_float(static_cast<unsigned>(vs[2 * tq + 9][dcol]) << 16U));
            mma_bf16(acc, ta, b0, b1);
            const int dc = col0 + n * 8 + static_cast<int>(tq) * 2;
            *reinterpret_cast<unsigned*>(out_u + g * D + dc) = pack_bf16(acc[0], acc[1]);
            *reinterpret_cast<unsigned*>(out_u + (g + 8) * D + dc) = pack_bf16(acc[2], acc[3]);
        }
    }
    if (tid < C) out_g[tid] = G[tid];
}

struct StageLayout32 {
    static constexpr int off_w = 0;
    static constexpr int off_q = off_w + C * kWS;
    static constexpr int off_k = off_q + C * kWS;
    static constexpr int off_u = off_k + C * kWS;
    static constexpr int off_p = off_u + C * kUS32;
    static constexpr int off_g = off_p + C * kPS;
    static constexpr int halfs = off_g + C * 2;  // 7,584 bf16 = 15,168 B/stage -> 30,336 B double-buffered!
};
constexpr std::size_t kSmemBytes32 = 2ULL * StageLayout32::halfs * sizeof(std::uint16_t);

// 128 CTAs (32 heads x 4 col-tiles of 32 cols), 2 warps (64 threads)/CTA, 100% cp.async double-buffered BF16 MMA.
__global__ void __launch_bounds__(64, 4) chunk_scan_bf16_c32_kernel(
    Rows rows, const std::uint16_t* __restrict__ ws, const std::uint16_t* __restrict__ qk_ws,
    const float* __restrict__ state_in, float* __restrict__ state_out, std::uint32_t count) {
    extern __shared__ __align__(16) std::uint16_t smem[];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const std::uint32_t h = blockIdx.x, kh = h % kKeyHeads, nch = gc::chunks(count);
    const int c0 = static_cast<int>(blockIdx.y * 32U);
    const int vw = warp * 16;
    const float* s_in = state_in + static_cast<std::size_t>(h) * D * D;
    float* s_out = state_out + static_cast<std::size_t>(h) * D * D;

    auto load = [&](std::uint32_t c, std::uint16_t* st) {
        const std::uint16_t* blk = ws + (static_cast<std::size_t>(c) * kValueHeads + h) * kBlkHalfs;
        const std::uint16_t* bw = blk;
        const std::uint16_t* bu = blk + kBlkW;
        const std::uint16_t* bp = bu + kBlkU;
        const float* bg = reinterpret_cast<const float*>(bp + kBlkP);
        const std::uint16_t* qkb = qk_ws + (static_cast<std::size_t>(c) * kKeyHeads + kh) * kQkHalfs;
#pragma unroll
        for (int n = tid; n < C * (D / 8); n += 64) {
            const int i = n >> 4, f = (n & 15) * 8;
            cp16z_u16(st + StageLayout32::off_w + i * kWS + f, bw + i * D + f, true);
            cp16z_u16(st + StageLayout32::off_q + i * kWS + f, qkb + i * D + f, true);
            cp16z_u16(st + StageLayout32::off_k + i * kWS + f, qkb + C * D + i * D + f, true);
        }
        {
            const int i = tid >> 2, f = (tid & 3) * 8;
            cp16z_u16(st + StageLayout32::off_u + i * kUS32 + f, bu + i * D + c0 + f, true);
        }
        if (tid < 32) {
            const int i = tid >> 1, f = (tid & 1) * 8;
            cp16z_u16(st + StageLayout32::off_p + i * kPS + f, bp + i * C + f, true);
        }
        if (tid < 4) cp16z_u16(st + StageLayout32::off_g + tid * 8, bg + tid * 4, true);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[D / 8][4];
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            acc[nt][e] = s_in[static_cast<std::size_t>(8 * nt + tcs::c_col(lane, e)) * D + c0 + vw + tcs::c_row(lane, e)];
    load(0U, smem);
    for (std::uint32_t c = 0; c < nch; ++c) {
        if (c + 1U < nch) load(c + 1U, smem + static_cast<int>((c + 1U) & 1U) * StageLayout32::halfs);
        else asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        const std::uint16_t* st = smem + static_cast<int>(c & 1U) * StageLayout32::halfs;
        const std::uint16_t* sw = st + StageLayout32::off_w;
        const std::uint16_t* sq = st + StageLayout32::off_q;
        const std::uint16_t* sk = st + StageLayout32::off_k;
        const std::uint16_t* su = st + StageLayout32::off_u;
        const std::uint16_t* sp = st + StageLayout32::off_p;
        const float* sg = reinterpret_cast<const float*>(st + StageLayout32::off_g);

        float x[2][4]{}, y[2][4]{};
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) {
            unsigned sa[4];
            sa[0] = pack_bf16(acc[2 * ks][0], acc[2 * ks][1]);
            sa[1] = pack_bf16(acc[2 * ks][2], acc[2 * ks][3]);
            sa[2] = pack_bf16(acc[2 * ks + 1][0], acc[2 * ks + 1][1]);
            sa[3] = pack_bf16(acc[2 * ks + 1][2], acc[2 * ks + 1][3]);
            const int k0 = 16 * ks + 2 * tq;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int i = 8 * ni + g;
                const unsigned wb0 = *reinterpret_cast<const unsigned*>(sw + i * kWS + k0);
                const unsigned wb1 = *reinterpret_cast<const unsigned*>(sw + i * kWS + k0 + 8);
                mma_bf16(x[ni], sa, wb0, wb1);
                const unsigned qb0 = *reinterpret_cast<const unsigned*>(sq + i * kWS + k0);
                const unsigned qb1 = *reinterpret_cast<const unsigned*>(sq + i * kWS + k0 + 8);
                mma_bf16(y[ni], sa, qb0, qb1);
            }
        }
        float u[2][4], o[2][4];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = 8 * ni + tcs::c_col(lane, e);
                const float uv = __uint_as_float(static_cast<unsigned>(su[i * kUS32 + vw + tcs::c_row(lane, e)]) << 16U);
                u[ni][e] = uv - x[ni][e];
                o[ni][e] = __expf(sg[i]) * y[ni][e];
            }
        unsigned ua[4];
        ua[0] = pack_bf16(u[0][0], u[0][1]);
        ua[1] = pack_bf16(u[0][2], u[0][3]);
        ua[2] = pack_bf16(u[1][0], u[1][1]);
        ua[3] = pack_bf16(u[1][2], u[1][3]);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int i = 8 * ni + g;
            const unsigned pb0 = *reinterpret_cast<const unsigned*>(sp + i * kPS + 2 * tq);
            const unsigned pb1 = *reinterpret_cast<const unsigned*>(sp + i * kPS + 2 * tq + 8);
            mma_bf16(o[ni], ua, pb0, pb1);
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const std::uint32_t r = c * C + static_cast<std::uint32_t>(8 * ni + tcs::c_col(lane, e));
                if (r < count) rows.core[static_cast<std::size_t>(r) * rows.stride + h * D + static_cast<std::uint32_t>(c0 + vw + tcs::c_row(lane, e))] = o[ni][e];
            }
        const float glast = sg[C - 1], dlast = __expf(glast);
        unsigned up[4];
        {
            const float d0 = __expf(glast - sg[2 * tq]);
            const float d1 = __expf(glast - sg[2 * tq + 1]);
            const float d2 = __expf(glast - sg[8 + 2 * tq]);
            const float d3 = __expf(glast - sg[8 + 2 * tq + 1]);
            up[0] = pack_bf16(u[0][0] * d0, u[0][1] * d1);
            up[1] = pack_bf16(u[0][2] * d0, u[0][3] * d1);
            up[2] = pack_bf16(u[1][0] * d2, u[1][1] * d3);
            up[3] = pack_bf16(u[1][2] * d2, u[1][3] * d3);
        }
#pragma unroll
        for (int nt = 0; nt < D / 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[nt][e] *= dlast;
            const int kk = 8 * nt + g;
            const unsigned kb0 = static_cast<unsigned>(sk[(2 * tq) * kWS + kk]) | (static_cast<unsigned>(sk[(2 * tq + 1) * kWS + kk]) << 16U);
            const unsigned kb1 = static_cast<unsigned>(sk[(8 + 2 * tq) * kWS + kk]) | (static_cast<unsigned>(sk[(9 + 2 * tq) * kWS + kk]) << 16U);
            mma_bf16(acc[nt], up, kb0, kb1);
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
    for (int nt = 0; nt < D / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            s_out[static_cast<std::size_t>(8 * nt + tcs::c_col(lane, e)) * D + c0 + vw + tcs::c_row(lane, e)] = acc[nt][e];
}

std::uint16_t* ensure_ws_bf16(std::uint32_t count) {
    const std::size_t need = static_cast<std::size_t>(gc::chunks(count)) * kValueHeads * kBlkHalfs;
    thread_local std::uint16_t* ws = nullptr;
    thread_local std::size_t cap = 0;
    if (need > cap) {
        if (ws) cudaFree(ws);
        check(cudaMalloc(&ws, need * sizeof(std::uint16_t)), "gdn bf16 chunk ws");
        cap = need;
    }
    return ws;
}
std::uint16_t* ensure_qk_bf16(std::uint32_t count) {
    const std::size_t need = static_cast<std::size_t>(gc::chunks(count)) * kKeyHeads * kQkHalfs;
    thread_local std::uint16_t* ws = nullptr;
    thread_local std::size_t cap = 0;
    if (need > cap) {
        if (ws) cudaFree(ws);
        check(cudaMalloc(&ws, need * sizeof(std::uint16_t)), "gdn bf16 qk ws");
        cap = need;
    }
    return ws;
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
    const std::size_t need = gc::workspace_floats(kValueHeads, count);
    thread_local float* ws = nullptr;
    thread_local std::size_t cap = 0;
    if (need > cap) {
        if (ws) cudaFree(ws);
        check(cudaMalloc(&ws, need * sizeof(float)), "gdn chunk ws");
        cap = need;
    }
    return ws;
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
    if (count >= 1 && count <= 8 && decode_fused_enabled() && tuning.state_type == RecurrentStateType::f32) {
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
    if (count >= 64U && gdn_tc::chunk_enabled() && tuning.state_type == RecurrentStateType::f32) {
        if (gdn_tc::chunk_mode() == 3) {
            std::uint16_t* ws16 = gdn_tc::bf16c::ensure_ws_bf16(count);
            std::uint16_t* qk16 = gdn_tc::bf16c::ensure_qk_bf16(count);
            gdn_tc::bf16c::chunk_prep_bf16_kernel<<<dim3(gdn_tc::gc::chunks(count), kValueHeads), 128, 0, stream>>>(rows, ws16, qk16, count);
            check(cudaGetLastError(), "gdn bf16 chunk prep");
            if (dop) cudaEventRecord(ev[3], stream);
            static std::uint64_t attr3_mask = 0;
            int dev = 0;
            cudaGetDevice(&dev);
            const std::uint64_t bit = (dev >= 0 && dev < 64) ? (std::uint64_t{1} << dev) : 0ULL;
            if (!bit || (attr3_mask & bit) == 0ULL) {
                check(cudaFuncSetAttribute(gdn_tc::bf16c::chunk_scan_bf16_c32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(gdn_tc::bf16c::kSmemBytes32)), "gdn bf16 chunk smem");
                attr3_mask |= bit;
            }
            gdn_tc::bf16c::chunk_scan_bf16_c32_kernel<<<dim3(kValueHeads, gdn_tc::gc::kDim / 32U), 64, gdn_tc::bf16c::kSmemBytes32, stream>>>(
                rows, ws16, qk16, state_in, state_out, count);
            check(cudaGetLastError(), "gdn bf16 chunk scan");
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
    if (count >= 1 && count <= 8 && decode_fused_enabled() && tuning.state_type == RecurrentStateType::f32) {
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
