// Seven TUs compile this file (build time only): this source as part 0 and six build-tree copies, each compiled with
// STRIX_Q4K_KNOWN_ROWS_PART=k (CMakeLists.txt, strix_q4k_a8_hip_probe; cmake/StrixTuPart.cmake), same target and flags.
// Without the macro the file compiles whole (tests/wfmt/hip_gsq.hip and every other direct includer).
// Every part takes the prelude (kernels, row types, device helpers, launch templates) and instantiates only the kernels its
// own host functions launch; a kernel instantiation has one owner part, and another part reaches it through the owner's
// host function (namespace detail below). No device function is called across TUs.
//   0 window + state   decode window, CSR admission, the prompt entry (enqueue_prefill: admission, prologue, CSR, route
//                      prune), hooks, and the iu8 WMMA gate / up of the prompt tail (the window's gate_up_chains bodies)
//   1 prefill int      A8 prompt tails: iu8 WMMA down, GSQ and dot4
//   2 prefill kquant   K-quant envelope and its prompt rows adapter
//   3 prefill f16      H32 and GSQ FP16 tails, the FP16 schedules of every tune but 80 / 82 / 88
//   4 prefill f16 prod FP16 schedules of tunes 80 / 82 / 88 (core2, G3, P1, DA16, tiers, TILE64, SMALL, direct B and its
//                      fragment probe, skew128)
//   5 w4a4             integer W4A4 body (full pass and the K-quant envelope's gate / up)
//   6 diag             decoder self-tests
// A kernel that is not a template is defined by its owner part only (the others see its declaration where a launch
// template names it); a header whose inline launchers instantiate kernels is included by the owner part only.
// Host state read or written by more than one part is one object per process: its accessor is an inline function of the
// named namespace (STRIX_MOE_PREFILL_SHARED_STATE here and in the included .inc files), never of the anonymous one.
#if defined(STRIX_Q4K_KNOWN_ROWS_PART)
#define STRIX_KR_PART(k) (STRIX_Q4K_KNOWN_ROWS_PART==(k))
#pragma clang diagnostic push  // each part uses a subset of the prelude's helpers
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-const-variable"
#pragma clang diagnostic ignored "-Wunused-member-function"
#else
#define STRIX_KR_PART(k) 1
#endif
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/levers.hpp"
#include "strix/profile/decline.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip_check.hpp"
#include "strix/prefill_moe_policy.hpp"
#include "strix/cohort_step_plan.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "strix/hip_arch_caps.hpp"
#include "moe_core/grouped_policy.hpp"
#include "moe_core/decode_schedule.hpp"
#include "moe_core/device_plan.hpp"
#if STRIX_KR_PART(0)
#include "moe_core/route_prune.hpp"  // its inline launchers instantiate the prune kernels: the part that enqueues them
#else
#include "strix/moe_route_prune.hpp"
#endif
#include "strix/moe_kquant_activation_plan.hpp"
#include "moe_core/kquant_block_reads.hpp"
#include "moe_core/kquant_code_operand.hpp"
#include "moe_core/kquant_header_scales.hpp"
#include "moe_core/int4_g128_a8_trait.hpp"
#include "moe_core/swiglu_h_tiles.hpp"
#include "core/lowprec_hip/q8_wmma_operand.hpp"
#include "strix/moe_route_bf16.hpp"
#include "strix/moe_q51_prompt_plan.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/hip_moe_q4k_a8_known_rows.hpp"
#include "dist/lockstep_capture_hip.hpp"
#include "strix/moe/routed_window_batch.hpp"
#include "moe_core/slot_sum.hpp"
#include "moe_core/hip_h32.hpp"
#include "strix/moe_a8_down_contract.hpp"
#include "strix/qpf2k_defaults.hpp"
#include "hip_prefill_pool.hpp"
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "A8 CSR gate/up requires strict floating-point semantics"
#endif
#include <hip/hip_fp16.h>
#include "moe_core/grouped_f16.hpp"
#include "moe_core/grouped_f16_skew.hpp"
#include "moe_core/grouped_rot_lut_f16.hpp"
#include "core/lowprec_hip/iu4r_rotate.hpp"
#include "core/register_schedule.hpp"
#include "core/hip_tile_resources.hpp"
#include "core/wmma_tiled_panel_hip.hpp"
#include "moe_core/hip_grouped_iu4_g64.hpp"  // integer W4A4 expert body, chain forms (expert_gemm_select Body::grouped_iu4a4)
#include "strix/q6p_registry.hpp"            // calibration tap of the expert rows (STRIX_IU4_TAP_DIR)
#if !STRIX_KR_PART(5)
#define STRIX_GROUPED_IU4A4_CSR_CONTRACT_ONLY  // the part that launches the rot body gets its kernels; the others its contract
#endif
#include "moe_core/grouped_iu4a4_csr.hpp"     // the rot form of that body (H128, activation groups of 32)
#undef STRIX_GROUPED_IU4A4_CSR_CONTRACT_ONLY
#include "ops/glu/glu.hpp"  // epilogue<Round::bf16>: the K-quant down's rounded raw-dot store (PrefillRows::rawdots_bf16)
#include <algorithm>
#include <atomic>
#include <cmath>
#include <array>
#include <type_traits>
#include <utility>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <limits>
#include <stdexcept>
#include <string>
#pragma clang fp contract(off)
#include "strix/hip_gsq_a8_groups.hpp"
#include "hip/weight/gsq_partial_trace.hpp"
#include "hip/weight/arch/gfx1151_gsq.hpp"
#include "hip/weight/gsq_sources.hpp"
#include "hip/weight/gsq_plan.hpp"

namespace strix::moe_q4k_a8::known_rows {
// Leaves the anonymous namespace for one definition: an inline function with external linkage, so its function-local
// static (or thread_local) is the same object in every part.
#define STRIX_MOE_PREFILL_SHARED_STATE(...) } __VA_ARGS__ namespace {
inline HipPrefillPoolOwner& prefill_pool_owner(){static HipPrefillPoolOwner owner;return owner;}
// Host entry points one part defines and another calls (the comment names the owner part).
namespace detail {
// What the tails of enqueue_prefill read from its common head (admission, prologue and CSR already enqueued).
struct PrefillTail {
    const Request& request; const PrefillRows& rows; unsigned count;
    const unsigned char* gate; const unsigned char* up; unsigned down_type; const unsigned char* down_weights;
    hipStream_t stream; int form; DirectBOperands direct_assets;
    bool q5k,q20; unsigned tune,cap,assignments,batches; bool certificate,gsq_route,wmma;
};
// The tunes whose FP16 schedules part 4 owns (they share kernel instantiations: the tier split of 82 launches 80 and 88).
constexpr bool prefill_f16_production_tune(unsigned tune) noexcept { return tune==80U||tune==82U||tune==88U; }
// part 0
void launch_f16_prefill_prologue(const PrefillRows& rows,unsigned count,unsigned hidden,unsigned top_k,unsigned experts,
    unsigned clear_words,uint4* a16,hipStream_t stream);
void enqueue_prefill_csr(const PrefillRows& rows,unsigned count,unsigned experts,unsigned top_k,unsigned cap,hipStream_t stream,
    bool certificate,bool pruned,const char* what);
void launch_prefill_wmma_gate_up(bool q5k,dim3 grid,hipStream_t stream,const unsigned char* gate,const unsigned char* up,
    const PrefillRows& rows,unsigned hidden,unsigned outputs);
// part 1
void prefill_tail_int(const PrefillTail&);
void enqueue_prefill_int4_g128(const Request& request,const PrefillRows& rows,unsigned count,unsigned clear_words,
    const unsigned char* gate,const unsigned char* up,const unsigned char* down_weights,hipStream_t stream,int form);
// part 2
void enqueue_prefill_kquant(const Request& request,const PrefillRows& rows,unsigned count,unsigned clear_words,
    const unsigned char* gate,const unsigned char* up,unsigned down_type,const unsigned char* down_weights,hipStream_t stream,int form,
    const ::strix::moe_core::grouped_iu4_g64::LayerImage* w4a4_gate=nullptr);
// part 3
void prefill_tail_h32(const PrefillTail&);
void enqueue_prefill_rot_lut(const Request& request,const PrefillRows& rows,unsigned count,unsigned clear_words,
    const RotLutPromptBanks& banks,hipStream_t stream);
void prefill_tail_gsq_f16(const PrefillTail&);
void prefill_tail_f16_tunes(const PrefillTail&);
// part 4
void prefill_tail_f16_production(const PrefillTail&);
void prefill_route_i8_admit(unsigned tune,unsigned down_type);
void launch_f16x_da16_mg(bool q5k,unsigned tune,dim3 project_grid,hipStream_t stream,const unsigned char* gate,
    const unsigned char* up,const PrefillRows& rows,unsigned hidden,unsigned outputs,uint4* a16,unsigned* arrive,uint4* image,
    bool h16=false);
// The plain BF16 slot down (down_prefill_f16x_da16_bf16) against the FP32 DA16 down it replaces, once per (tune, down):
// q51_prompt::resources_admitted (no residency loss, no private memory, <= 192 VGPRs). Prints one line; true = admitted.
bool route_bf16_plain_resources(unsigned tune,unsigned down_type);
// part 5
void enqueue_prefill_w4a4(const Request& request,const PrefillRows& rows,unsigned count,unsigned clear_words,
    const ::strix::moe_core::grouped_iu4_g64::LayerImage& image,hipStream_t stream);
void kquant_w4a4_gate_rot(const Request& request,const PrefillRows& rows,unsigned count,unsigned assignments,unsigned batches,
    unsigned cap,const ::strix::moe_core::grouped_iu4_g64::LayerImage& image,hipStream_t stream);
void kquant_w4a4_gate_g64(const Request& request,const PrefillRows& rows,unsigned count,unsigned assignments,unsigned batches,
    unsigned cap,const ::strix::moe_core::grouped_iu4_g64::LayerImage& image,hipStream_t stream);
}  // namespace detail
// The locals of enqueue_prefill a tail body reads, under their names there.
#define STRIX_KR_PREFILL_TAIL_LOCALS(t) \
    [[maybe_unused]] const Request& request=(t).request; [[maybe_unused]] const PrefillRows& rows=(t).rows; \
    [[maybe_unused]] unsigned count=(t).count; [[maybe_unused]] const unsigned char* gate=(t).gate; \
    [[maybe_unused]] const unsigned char* up=(t).up; [[maybe_unused]] unsigned down_type=(t).down_type; \
    [[maybe_unused]] const unsigned char* down_weights=(t).down_weights; [[maybe_unused]] hipStream_t stream=(t).stream; \
    [[maybe_unused]] int form=(t).form; [[maybe_unused]] DirectBOperands direct_assets=(t).direct_assets; \
    [[maybe_unused]] const bool q5k=(t).q5k,q20=(t).q20; \
    [[maybe_unused]] const unsigned tune=(t).tune,cap=(t).cap,assignments=(t).assignments,batches=(t).batches; \
    [[maybe_unused]] const bool certificate=(t).certificate,gsq_route=(t).gsq_route,wmma=(t).wmma;
namespace {
#if defined(STRIX_Q4K_KNOWN_ROWS_PART)
// Build-time parts only; never called. The device optimiser folds a helper argument that is one constant at every call
// site of a TU into the helper before it inlines it (LLVM's interprocedural constant propagation over the internalised
// device module), and the kernels that call the helper then get other instructions for the same arithmetic. The whole
// file passes three widths to __shfl_xor: 32 in the lane reductions, 16 in the route I8 magnitude reduction
// (hip_moe_route_bf16.inc) and a wider group in the integer W4A4 body. A part that holds only reductions would see one.
// This function keeps the widths of the whole file in every part, so each part compiles its kernels to the instructions
// of the single TU; the ISA comparison of the parts against the whole file is the check.
[[gnu::used]] __device__ float part_shfl_xor_widths(float value,unsigned bits,int lanes) {
    return __shfl_xor(value,lanes,64)+static_cast<float>(__shfl_xor(bits,lanes,16));
}
#endif
// A8 gate/up epilogues of the decode window (project_window<A8Down>, project_window_split<A8Down>,
// project_window_q20 and the iq project body without Prefill): their down kernels (down_window, down_window_q20,
// down_window_iq) read only down_codes / down_deltas / down_sums, and a nonfinite value fails closed through status.
// The FP32 h and u (g on the nonfinite path) these epilogues stored in `output` had no reader: 8 B per (row, slot,
// feature) of unread traffic next to 1.25 B of codes and metadata. true restores those stores (a debugging witness,
// not an execution route); every byte a kernel reads is the same either way. The float profile, the prompt
// (Prefill) A8 forms, whose tests compare every written byte across forms, and the K-quant envelope keep theirs.
inline constexpr bool a8_float_witness = false;
unsigned prefill_pool_rows(){return prefill_pool_owner().rows();}
template<unsigned N> struct RowPointers {
    const signed char* codes[N]{}; const float* deltas[N]{}; const int* sums[N]{};
    const unsigned* routes[N]{}; unsigned* status[N]{}; float* output[N]{};
    signed char* down_codes[N]{}; float* down_deltas[N]{}; int* down_sums[N]{};
    float* rawdots[N]{};
};
// By-value kernel table of a union of up to max_union_rows rows.
struct DeviceRows : RowPointers<max_union_rows> {};
// Host rows of any union; a wide cohort union (more than max_union_rows rows) uploads them as the
// workspace columns of DeviceRowsTable, which the same kernels index exactly like DeviceRows.
using HostRows = RowPointers<max_cohort_union_rows>;
struct DeviceRowsTable {
    const signed char* const* codes{}; const float* const* deltas{}; const int* const* sums{};
    const unsigned* const* routes{}; unsigned* const* status{}; float* const* output{};
    signed char* const* down_codes{}; float* const* down_deltas{}; int* const* down_sums{};
    float* const* rawdots{};
};
struct DeviceCsr {
    unsigned* summary; unsigned* offsets; unsigned* touched;
    unsigned* rows; unsigned* slots; unsigned* experts; unsigned* begins;
};
template<bool PackedBatches>
__device__ __forceinline__ moe::RoutedWindowBatch window_batch(const DeviceCsr& csr, unsigned index) {
    if constexpr(PackedBatches) return moe::unpack_routed_window_batch(csr.experts[index]);
    else {
        const unsigned begin=csr.begins[index];
        return {csr.experts[index],begin,csr.begins[index+1U]-begin};
    }
}
using strix::hip_check;
__device__ int dot(int a,unsigned b,int acc) {
    return STRIX_HIP_SUDOT4(true,a,false,static_cast<int>(b),acc,false);
}
__device__ unsigned factor(uint4 header,unsigned group,bool minimum) {
    const unsigned shift=8U*(group&3U);
    const unsigned a=(header.y>>shift)&255U,b=(header.z>>shift)&255U,c=(header.w>>shift)&255U;
    return group<4U?(minimum?b:a)&63U:minimum?(c>>4U)|((b>>6U)<<4U):(c&15U)|((a>>6U)<<4U);
}
struct Coefficient {
    uint4 low,high;
    unsigned scale0,scale1,minimum0,minimum1;
    float d,dm;
};
__device__ Coefficient coefficient(uint4 hd,uint4 q,unsigned p) {
    constexpr unsigned mask=0x0f0f0f0fU;
    return {{q.x&mask,q.y&mask,q.z&mask,q.w&mask},
        {(q.x>>4U)&mask,(q.y>>4U)&mask,(q.z>>4U)&mask,(q.w>>4U)&mask},
        factor(hd,2U*p,false),factor(hd,2U*p+1U,false),factor(hd,2U*p,true),factor(hd,2U*p+1U,true),
        __half2float(__ushort_as_half(static_cast<unsigned short>(hd.x&65535U))),
        __half2float(__ushort_as_half(static_cast<unsigned short>(hd.x>>16U)))};
}
__device__ Coefficient coefficient(const unsigned char* packed,unsigned c,unsigned p) {
    return coefficient(*reinterpret_cast<const uint4*>(packed),*reinterpret_cast<const uint4*>(packed+16U+c*16U),p);
}
__device__ __forceinline__ float paired(Coefficient q,int4 a0,int4 a1,int s0,int s1,float e0,float e1) {
    int r0=dot(a0.x,q.low.x,0);r0=dot(a0.y,q.low.y,r0);r0=dot(a0.z,q.low.z,r0);r0=dot(a0.w,q.low.w,r0);
    int r1=dot(a1.x,q.high.x,0);r1=dot(a1.y,q.high.y,r1);r1=dot(a1.z,q.high.z,r1);r1=dot(a1.w,q.high.w,r1);
    r0+=strix::hip_wave32_dpp::xor32(r0, 1);r1+=strix::hip_wave32_dpp::xor32(r1, 1);
    const int i0=static_cast<int>(q.scale0)*r0,i1=static_cast<int>(q.scale1)*r1;
    const int j0=static_cast<int>(q.minimum0)*s0,j1=static_cast<int>(q.minimum1)*s1;
    const float u0=q.d*static_cast<float>(i0),v0=q.dm*static_cast<float>(j0),t0=u0-v0;
    const float u1=q.d*static_cast<float>(i1),v1=q.dm*static_cast<float>(j1),t1=u1-v1;
    const float c0=e0*t0,c1=e1*t1;
    return c0+c1;
}

// Row status (and prefill summary) bit set by the gate/up projection itself for a non-finite
// (row, slot). The projection kernels' entry checks ignore it: another CTA of the same launch may
// already have set it, and skipping on it would make the written bytes depend on CTA order.
constexpr unsigned projection_nonfinite=8U;
// The public component does not trust caller-provided device CSR contents.
// Admit the complete assignment permutation before any projection CTA.
#if STRIX_KR_PART(0)  // launched by enqueue
__global__ void admit_csr(DeviceRows view,DeviceCsr csr,unsigned rows,unsigned experts,unsigned top_k) {
    if(threadIdx.x) return;
    unsigned failure=csr.summary[0];
    for(unsigned r=0;r<rows;++r)failure|=*view.status[r];
    if(failure){csr.summary[0]=failure;return;}
    const unsigned count=rows*top_k,batches=csr.summary[2],touched=csr.summary[1];
    bool bad=csr.summary[3]!=count||csr.summary[6]!=rows||csr.summary[7]!=1U||
        !batches||batches>count||!touched||touched>experts||touched>count;
    if(!bad) {
        bad=csr.offsets[0]!=0U||csr.offsets[experts]!=count||csr.begins[0]!=0U||csr.begins[batches]!=count;
        for(unsigned e=0;e<experts;++e)bad|=csr.offsets[e]>csr.offsets[e+1U]||csr.offsets[e+1U]>count;
        for(unsigned t=0;t<touched;++t) {
            const auto e=csr.touched[t];
            bad|=e>=experts||(t&&e<=csr.touched[t-1U]);
            if(e<experts)bad|=csr.offsets[e]==csr.offsets[e+1U];
        }
    }
    // The row table can describe a union of windows. Each batch must fit
    // the staged projections below, and the permutation covers the whole union.
    unsigned seen[(max_assignments + 31U) / 32U]={};
    bad |= count > max_assignments;
    if(!bad) for(unsigned b=0;b<batches;++b) {
        const auto begin=csr.begins[b],end=csr.begins[b+1U],e=csr.experts[b];
        if(e>=experts||begin>=end||end>count||end-begin>rows||end-begin>8U||(b&&e<csr.experts[b-1U])){bad=true;break;}
        if(begin<csr.offsets[e]||end>csr.offsets[e+1U]){bad=true;break;}
        for(unsigned a=begin;a<end;++a) {
            const auto r=csr.rows[a],slot=csr.slots[a];
            if(r>=rows||slot>=top_k){bad=true;break;}
            const auto key=r*top_k+slot;
            const auto bit=1U<<(key%32U);
            if((seen[key/32U]&bit)||view.routes[r][slot]!=e){bad=true;break;}
            seen[key/32U]|=bit;
        }
        if(bad)break;
    }
    if(!bad)for(unsigned a=0;a<count;++a)bad|=(seen[a/32U]&(1U<<(a%32U)))==0U;
    if(bad) {
        atomicOr(csr.summary,invalid_route);
        for(unsigned r=0;r<rows;++r)atomicOr(view.status[r],invalid_route);
    }
}
#endif

template<unsigned Rows>
__global__ void project_csr(const unsigned char* gate,const unsigned char* up,DeviceRows view,DeviceCsr csr,
    unsigned hidden,unsigned outputs) {
    if(csr.summary[0]||blockIdx.y>=csr.summary[2])return;
    const auto begin=csr.begins[blockIdx.y],end=csr.begins[blockIdx.y+1U],expert=csr.experts[blockIdx.y];
    __shared__ __align__(16) signed char local_codes[Rows][max_hidden];
    __shared__ __align__(16) float local_deltas[Rows][max_hidden/32U];
    __shared__ __align__(16) int local_sums[Rows][max_hidden/32U];
#pragma unroll
    for(unsigned a=0;a<Rows;++a)if(begin+a<end) {
        const auto r=csr.rows[begin+a];
        for(unsigned i=threadIdx.x;i<hidden;i+=256U)local_codes[a][i]=view.codes[r][i];
        for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U){local_deltas[a][i]=view.deltas[r][i];local_sums[a][i]=view.sums[r][i];}
    }
    __syncthreads();
    const unsigned lane=threadIdx.x&31U,c=lane&7U,p=c/2U,h=c&1U;
    const unsigned out=blockIdx.x*32U+(threadIdx.x/32U)*4U+lane/8U,blocks=hidden/256U;
    const auto offset=(static_cast<unsigned long long>(expert)*outputs+out)*blocks*144U;
    const unsigned g0=2U*p,g1=g0+1U;
    float acc_gate[Rows]={},acc_up[Rows]={};
#pragma unroll 1
    for(unsigned block=0;block<blocks;++block) {
        // Packed bytes, factors and half headers are decoded once per tile.
        const auto gate_coefficient=coefficient(gate+offset+block*144U,c,p);
        const auto up_coefficient=coefficient(up+offset+block*144U,c,p);
#pragma unroll
        for(unsigned a=0;a<Rows;++a)if(begin+a<end) {
            const int4 a0=*reinterpret_cast<const int4*>(local_codes[a]+block*256U+p*64U+h*16U);
            const int4 a1=*reinterpret_cast<const int4*>(local_codes[a]+block*256U+p*64U+32U+h*16U);
            const int s0=local_sums[a][block*8U+g0],s1=local_sums[a][block*8U+g1];
            const float e0=local_deltas[a][block*8U+g0],e1=local_deltas[a][block*8U+g1];
            const float gate_pair=paired(gate_coefficient,a0,a1,s0,s1,e0,e1);
            acc_gate[a]=acc_gate[a]+gate_pair;
            const float up_pair=paired(up_coefficient,a0,a1,s0,s1,e0,e1);
            acc_up[a]=acc_up[a]+up_pair;
        }
    }
#pragma unroll
    for(unsigned a=0;a<Rows;++a)if(begin+a<end) {
        acc_gate[a]=acc_gate[a]+strix::hip_wave32_dpp::xor32(acc_gate[a], 2);acc_gate[a]=acc_gate[a]+strix::hip_wave32_dpp::xor32(acc_gate[a], 4);
        acc_up[a]=acc_up[a]+strix::hip_wave32_dpp::xor32(acc_up[a], 2);acc_up[a]=acc_up[a]+strix::hip_wave32_dpp::xor32(acc_up[a], 4);
        if(c==0U) {
            const auto r=csr.rows[begin+a],slot=csr.slots[begin+a];
            view.output[r][(slot*2U)*outputs+out]=acc_gate[a];view.output[r][(slot*2U+1U)*outputs+out]=acc_up[a];
        }
    }
}
__device__ bool nonfinite(float x){return (__float_as_uint(x)&0x7fffffffU)>=0x7f800000U;}
// Serial Q5_K A8G32 pair (project_q5k): unsigned five-bit codes from qs/qh,
// then the project/project_csr affine and pair order.
__device__ __forceinline__ float paired_q5k(uint4 hd,uint4 q,uint4 qh,unsigned p,int4 a0,int4 a1,int s0,int s1,float e0,float e1) {
    constexpr unsigned mask=0x0f0f0f0fU;
    const auto g0=2U*p,g1=g0+1U;
    const uint4 q0{(q.x&mask)|(((qh.x>>g0)&0x01010101U)<<4U),
        (q.y&mask)|(((qh.y>>g0)&0x01010101U)<<4U),
        (q.z&mask)|(((qh.z>>g0)&0x01010101U)<<4U),
        (q.w&mask)|(((qh.w>>g0)&0x01010101U)<<4U)};
    const uint4 q1{((q.x>>4U)&mask)|(((qh.x>>g1)&0x01010101U)<<4U),
        ((q.y>>4U)&mask)|(((qh.y>>g1)&0x01010101U)<<4U),
        ((q.z>>4U)&mask)|(((qh.z>>g1)&0x01010101U)<<4U),
        ((q.w>>4U)&mask)|(((qh.w>>g1)&0x01010101U)<<4U)};
    int r0=dot(a0.x,q0.x,0);r0=dot(a0.y,q0.y,r0);r0=dot(a0.z,q0.z,r0);r0=dot(a0.w,q0.w,r0);
    int r1=dot(a1.x,q1.x,0);r1=dot(a1.y,q1.y,r1);r1=dot(a1.z,q1.z,r1);r1=dot(a1.w,q1.w,r1);
    r0+=strix::hip_wave32_dpp::xor32(r0, 1);r1+=strix::hip_wave32_dpp::xor32(r1, 1);
    const int i0=static_cast<int>(factor(hd,g0,false))*r0,i1=static_cast<int>(factor(hd,g1,false))*r1;
    const int j0=static_cast<int>(factor(hd,g0,true))*s0;
    const int j1=static_cast<int>(factor(hd,g1,true))*s1;
    const float d=__half2float(__ushort_as_half(static_cast<unsigned short>(hd.x&65535U)));
    const float dm=__half2float(__ushort_as_half(static_cast<unsigned short>(hd.x>>16U)));
    const float u0=d*static_cast<float>(i0),v0=dm*static_cast<float>(j0),t0=u0-v0;
    const float u1=d*static_cast<float>(i1),v1=dm*static_cast<float>(j1),t1=u1-v1;
    const float c0=e0*t0,c1=e1*t1;
    return c0+c1;
}
__device__ float divide_rne(float a,float b){return a/b;}
// project_csr arithmetic (Q4_K, or the serial Q5_K pair) with every K block of
// a Q4_K matrix loaded before its chains (each wave fetches four complete
// packed rows at once). Batch rows are staged G at a time; a batch wider than
// G re-reads its weight slice from cache per group. Epilogue per
// (row,slot,output): the float profile's finite scan/SiLU/scan, or (A8Down)
// the serial A8 down activation quantizer on the block's 32-output group.
// Chunk: Q4_K K blocks held in registers at once (fewer lets more waves stay resident;
// each accumulator still adds its blocks in ascending order).
template<unsigned G,bool Q5K,bool A8Down,unsigned Chunk=max_hidden/256U,class View=DeviceRows,bool PackedBatches=false>
__global__ __launch_bounds__(256) void project_window(const unsigned char* gate,const unsigned char* up,View view,DeviceCsr csr,
    unsigned rows,unsigned hidden,unsigned outputs) {
    // A dead batch block returns before the status scan; it returns in either order (moe::routed_window_block_live).
    if(blockIdx.y>=csr.summary[2])return;
    unsigned failure=csr.summary[0];
    for(unsigned r=0;r<rows;++r)failure|=*view.status[r];
    if(failure&~projection_nonfinite)return;
    const auto [expert,begin,count]=window_batch<PackedBatches>(csr,blockIdx.y);
    __shared__ __align__(16) signed char local_codes[G][max_hidden];
    __shared__ __align__(16) float local_deltas[G][max_hidden/32U];
    __shared__ __align__(16) int local_sums[G][max_hidden/32U];
    __shared__ float tile[2][G][32];
    const unsigned lane=threadIdx.x&31U,c=lane&7U,p=c/2U,h=c&1U,wave=threadIdx.x/32U;
    const unsigned out=blockIdx.x*32U+wave*4U+lane/8U,blocks=hidden/256U;
    constexpr unsigned block_bytes=Q5K?176U:144U;
    const auto offset=(static_cast<unsigned long long>(expert)*outputs+out)*blocks*block_bytes;
    const unsigned g0=2U*p,g1=g0+1U;
    constexpr unsigned max_blocks=max_hidden/256U;
    for(unsigned group=0;group<count;group+=G) {
        if(group)__syncthreads();
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
            const auto r=csr.rows[begin+group+a];
            for(unsigned i=16U*threadIdx.x;i<hidden;i+=4096U)
                *reinterpret_cast<int4*>(local_codes[a]+i)=*reinterpret_cast<const int4*>(view.codes[r]+i);
            for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U){local_deltas[a][i]=view.deltas[r][i];local_sums[a][i]=view.sums[r][i];}
        }
        __syncthreads();
        float acc[2][G]={};
#pragma unroll 1
        for(unsigned m=0;m<2U;++m) {
            const unsigned char* w=(m==0U?gate:up)+offset;
            if constexpr(Q5K) {
#pragma unroll 1
                for(unsigned b=0;b<blocks;++b) {
                    const auto* packed=w+b*176U;
                    const uint4 hd=*reinterpret_cast<const uint4*>(packed);
                    const uint4 q=*reinterpret_cast<const uint4*>(packed+48U+c*16U);
                    const uint4 qh=*reinterpret_cast<const uint4*>(packed+16U+h*16U);
#pragma unroll
                    for(unsigned a=0;a<G;++a)if(group+a<count) {
                        const int4 a0=*reinterpret_cast<const int4*>(local_codes[a]+b*256U+p*64U+h*16U);
                        const int4 a1=*reinterpret_cast<const int4*>(local_codes[a]+b*256U+p*64U+32U+h*16U);
                        const float pair=paired_q5k(hd,q,qh,p,a0,a1,local_sums[a][b*8U+g0],local_sums[a][b*8U+g1],
                            local_deltas[a][b*8U+g0],local_deltas[a][b*8U+g1]);
                        acc[m][a]=acc[m][a]+pair;
                    }
                }
            } else {
#pragma unroll
                for(unsigned first=0;first<max_blocks;first+=Chunk) {
                uint4 hd[Chunk],q[Chunk];
                // Unconditional loads (a block past the matrix re-reads the last one and is never used): a guard
                // around each load made the wait-count pass drain the queue after every block, so a wave kept one
                // block in flight. Products and their order are unchanged.
#pragma unroll
                for(unsigned i=0;i<Chunk;++i) {
                    const unsigned b=min(first+i,blocks-1U);
                    hd[i]=*reinterpret_cast<const uint4*>(w+b*144U);q[i]=*reinterpret_cast<const uint4*>(w+b*144U+16U+c*16U);
                }
#pragma unroll
                for(unsigned i=0;i<Chunk;++i)if(first+i<blocks) {
                    const unsigned b=first+i;
                    const auto k=coefficient(hd[i],q[i],p);
#pragma unroll
                    for(unsigned a=0;a<G;++a)if(group+a<count) {
                        const int4 a0=*reinterpret_cast<const int4*>(local_codes[a]+b*256U+p*64U+h*16U);
                        const int4 a1=*reinterpret_cast<const int4*>(local_codes[a]+b*256U+p*64U+32U+h*16U);
                        const float pair=paired(k,a0,a1,local_sums[a][b*8U+g0],local_sums[a][b*8U+g1],
                            local_deltas[a][b*8U+g0],local_deltas[a][b*8U+g1]);
                        acc[m][a]=acc[m][a]+pair;
                    }
                }
                }
            }
        }
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
#pragma unroll
            for(unsigned m=0;m<2U;++m){acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 2);acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 4);}
            if constexpr(A8Down) {
                if(c==0U){tile[0][a][out%32U]=acc[0][a];tile[1][a][out%32U]=acc[1][a];}
            } else if(c==0U) {
                const auto r=csr.rows[begin+group+a],slot=csr.slots[begin+group+a];
                const float g=acc[0][a],u=acc[1][a],silu=(g/(1.0F+expf(-g)))*u;
                view.output[r][(slot*2U)*outputs+out]=silu;view.output[r][(slot*2U+1U)*outputs+out]=u;
                if(nonfinite(g)||nonfinite(u)||nonfinite(silu))atomicOr(view.status[r],projection_nonfinite);
            }
        }
        if constexpr(A8Down) {
            // Serial down_activation_quantize for group blockIdx.x of each staged
            // (row,slot): same lane = feature, collectives and fail-closed writes.
            // One wave per staged (row, slot): rows are independent, each keeps the serial quantizer.
            __syncthreads();
            {
                for(unsigned a=wave;a<G;a+=8U)if(group+a<count) {
                    const auto r=csr.rows[begin+group+a],slot=csr.slots[begin+group+a];
                    const unsigned feature=blockIdx.x*32U+lane,at=slot*2U*outputs+feature;
                    const float g=tile[0][a][lane],u=tile[1][a][lane];
                    const float hv=(g/(1.0F+expf(-g)))*u;
                    if constexpr(a8_float_witness)view.output[r][at+outputs]=u;
                    const unsigned bad=static_cast<unsigned>(__ballot(!isfinite(g)||!isfinite(u)||!isfinite(hv)));
                    if(bad!=0){if constexpr(a8_float_witness)view.output[r][at]=g;if(lane==0)atomicOr(view.status[r],projection_nonfinite);continue;}
                    float x=fabsf(hv);
                    for(int stride=16;stride!=0;stride/=2) x=fmaxf(x,strix::hip_wave32_dpp::xor32(x, stride));
                    const bool tiny=x>0.0F && x<0x1p-119F;
                    const float delta=x==0.0F || tiny?1.0F:divide_rne(x,127.0F);
                    const float rounded=tiny?0.0F:rintf(divide_rne(hv,delta));
                    const int code=static_cast<int>(fminf(127.0F,fmaxf(-127.0F,rounded)));
                    int sum=code;
                    for(int stride=16;stride!=0;stride/=2) sum+=strix::hip_wave32_dpp::xor32(sum, stride);
                    if constexpr(a8_float_witness)view.output[r][at]=hv;
                    view.down_codes[r][slot*outputs+feature]=static_cast<signed char>(code);
                    if(lane==0){view.down_deltas[r][slot*(outputs/32U)+blockIdx.x]=delta;view.down_sums[r][slot*(outputs/32U)+blockIdx.x]=sum;}
                }
            }
        }
    }
}
__device__ unsigned down_u16(const unsigned char* p) {
    return static_cast<unsigned>(p[0])|(static_cast<unsigned>(p[1])<<8U);
}
__device__ unsigned down_u32(const unsigned char* p) {return down_u16(p)|(down_u16(p+2U)<<16U);}
__device__ unsigned down_q51_word(const unsigned char* block,unsigned first) {
    const unsigned high=down_u32(block+4U);
    unsigned result=0;
#pragma unroll
    for(unsigned j=0;j<4U;++j) {
        const unsigned i=first+j;
        const unsigned packed=block[8U+i%16U];
        const unsigned low=(i<16U?packed:packed>>4U)&15U;
        const unsigned q=low|(((high>>i)&1U)<<4U);
        result|=q<<(8U*j);
    }
    return result;
}
// Opt-in R16 projection: G-row activation staging, one weight load per expert batch.
// Singleton (packed float batches): a batch of one assignment (moe::routed_window_singleton) stages nothing. Each
// lane reads its two code words, sums and deltas per block from the row, and the two lane-0 results stay in
// registers until the SiLU store, so the block has no LDS and no barrier. Operands, pair order and the epilogue
// expression are the staged form's.
template<unsigned G,bool Q5K,bool A8Down,bool PackedBatches=false,bool Singleton=false>
__global__ __launch_bounds__(256) void project_window_split(const unsigned char* gate,const unsigned char* up,DeviceRows view,DeviceCsr csr,
    unsigned rows,unsigned hidden,unsigned outputs) {
    static_assert(!Singleton||(PackedBatches&&!A8Down),"the singleton form belongs to the single-read float batches");
    // A dead batch block returns before the status scan; it returns in either order (moe::routed_window_block_live).
    if(blockIdx.y>=csr.summary[2])return;
    unsigned failure=csr.summary[0];
    for(unsigned r=0;r<rows;++r)failure|=*view.status[r];
    if(failure&~projection_nonfinite)return;
    const auto [expert,begin,count]=window_batch<PackedBatches>(csr,blockIdx.y);
    if constexpr(Singleton) {
        if(moe::routed_window_singleton(count)) {
            // One row (count == 1): its codes, sums and deltas straight from the row, the staged loop's weight loads,
            // pair order and epilogue. A separate path that returns: nothing of it stays live across the staged form
            // (a shared m loop or prelude kept its values live there and spilled). The row operands stream
            // one block ahead and a scheduling barrier closes each block, so the compiler cannot hoist every block's
            // operands next to the register-resident weights. The path comes before the staged form's shared memory and
            // indices and computes its own from an opaque copy of the thread index (same value, no instruction), so no
            // index or weight offset is computed once for both paths and kept live in the staged form (that spilled).
            unsigned thread=threadIdx.x;
            asm volatile("" : "+v"(thread));
            const unsigned lane=thread&31U,c=lane&7U,p=c/2U,h=c&1U,wave=thread/32U;
            const unsigned out=blockIdx.x*32U+wave*4U+lane/8U,blocks=hidden/256U;
            constexpr unsigned block_bytes=Q5K?176U:144U;
            const auto offset=(static_cast<unsigned long long>(expert)*outputs+out)*blocks*block_bytes;
            const unsigned g0=2U*p,g1=g0+1U;
            constexpr unsigned max_blocks=max_hidden/256U;
            const auto r=csr.rows[begin];
            const signed char* codes=view.codes[r];const float* deltas=view.deltas[r];const int* sums=view.sums[r];
            struct Operands{int4 a0,a1;int s0,s1;float d0,d1;};
            const auto operands=[&](unsigned b){
                return Operands{*reinterpret_cast<const int4*>(codes+b*256U+p*64U+h*16U),
                    *reinterpret_cast<const int4*>(codes+b*256U+p*64U+32U+h*16U),
                    sums[b*8U+g0],sums[b*8U+g1],deltas[b*8U+g0],deltas[b*8U+g1]};
            };
            float direct_acc[2]={};
#pragma unroll 1
            for(unsigned m=0;m<2U;++m) {
                const unsigned char* w=(m==0U?gate:up)+offset;
                uint4 staged_weights[Q5K?3U:2U][max_blocks];
#pragma unroll
                for(unsigned b=0;b<max_blocks;++b)if(b<blocks) {
                    const auto* packed=w+b*block_bytes;
                    staged_weights[0][b]=*reinterpret_cast<const uint4*>(packed);
                    staged_weights[1][b]=*reinterpret_cast<const uint4*>(packed+(Q5K?48U:16U)+c*16U);
                    if constexpr(Q5K)staged_weights[2][b]=*reinterpret_cast<const uint4*>(packed+16U+h*16U);
                }
                Operands next{};
                if(blocks!=0U)next=operands(0U);
                float acc=0.0F;
#pragma unroll
                for(unsigned b=0;b<max_blocks;++b)if(b<blocks) {
                    const Operands now=next;
                    if(b+1U<blocks)next=operands(b+1U);
                    float pair;
                    if constexpr(Q5K)pair=paired_q5k(staged_weights[0][b],staged_weights[1][b],staged_weights[2][b],p,
                        now.a0,now.a1,now.s0,now.s1,now.d0,now.d1);
                    else pair=paired(coefficient(staged_weights[0][b],staged_weights[1][b],p),now.a0,now.a1,
                        now.s0,now.s1,now.d0,now.d1);
                    acc=acc+pair;
                    __builtin_amdgcn_sched_barrier(0);
                }
                acc=acc+__shfl_xor(acc,2,32);
                acc=acc+__shfl_xor(acc,4,32);
                direct_acc[m]=acc;
            }
            // The staged epilogue of the one (row, slot), from the registers of the lanes that hold the results.
            if(c==0U) {
                const auto slot=csr.slots[begin];
                const float g=direct_acc[0],u=direct_acc[1];
                const float silu=(g/(1.0F+expf(-g)))*u;
                view.output[r][(slot*2U)*outputs+out]=silu;view.output[r][(slot*2U+1U)*outputs+out]=u;
                if(nonfinite(g)||nonfinite(u)||nonfinite(silu))atomicOr(view.status[r],projection_nonfinite);
            }
            return;
        }
    }
    __shared__ __align__(16) signed char local_codes[G][max_hidden];
    __shared__ __align__(16) float local_deltas[G][max_hidden/32U];
    __shared__ __align__(16) int local_sums[G][max_hidden/32U];
    __shared__ float tile[2][16][32];
    const unsigned lane=threadIdx.x&31U,c=lane&7U,p=c/2U,h=c&1U,wave=threadIdx.x/32U;
    const unsigned out=blockIdx.x*32U+wave*4U+lane/8U,blocks=hidden/256U;
    constexpr unsigned block_bytes=Q5K?176U:144U;
    const auto offset=(static_cast<unsigned long long>(expert)*outputs+out)*blocks*block_bytes;
    const unsigned g0=2U*p,g1=g0+1U;
    constexpr unsigned max_blocks=max_hidden/256U;
    static_assert(G==4U || G==8U);
#pragma unroll 1
    for(unsigned m=0;m<2U;++m) {
        const unsigned char* w=(m==0U?gate:up)+offset;
        uint4 staged_weights[Q5K?3U:2U][max_blocks];
#pragma unroll
        for(unsigned b=0;b<max_blocks;++b)if(b<blocks) {
            const auto* packed=w+b*block_bytes;
            staged_weights[0][b]=*reinterpret_cast<const uint4*>(packed);
            staged_weights[1][b]=*reinterpret_cast<const uint4*>(packed+(Q5K?48U:16U)+c*16U);
            if constexpr(Q5K)staged_weights[2][b]=*reinterpret_cast<const uint4*>(packed+16U+h*16U);
        }
        for(unsigned group=0;group<count;group+=G) {
            __syncthreads();
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
            const auto r=csr.rows[begin+group+a];
            for(unsigned i=16U*threadIdx.x;i<hidden;i+=4096U)
                *reinterpret_cast<int4*>(local_codes[a]+i)=*reinterpret_cast<const int4*>(view.codes[r]+i);
            for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U){local_deltas[a][i]=view.deltas[r][i];local_sums[a][i]=view.sums[r][i];}
        }
        __syncthreads();
        float acc[G]={};
#pragma unroll
        for(unsigned b=0;b<max_blocks;++b)if(b<blocks) {
#pragma unroll
            for(unsigned a=0;a<G;++a)if(group+a<count) {
                const int4 a0=*reinterpret_cast<const int4*>(local_codes[a]+b*256U+p*64U+h*16U);
                const int4 a1=*reinterpret_cast<const int4*>(local_codes[a]+b*256U+p*64U+32U+h*16U);
                float pair;
                if constexpr(Q5K)pair=paired_q5k(staged_weights[0][b],staged_weights[1][b],staged_weights[2][b],p,a0,a1,
                    local_sums[a][b*8U+g0],local_sums[a][b*8U+g1],local_deltas[a][b*8U+g0],local_deltas[a][b*8U+g1]);
                else pair=paired(coefficient(staged_weights[0][b],staged_weights[1][b],p),a0,a1,
                    local_sums[a][b*8U+g0],local_sums[a][b*8U+g1],local_deltas[a][b*8U+g0],local_deltas[a][b*8U+g1]);
                acc[a]=acc[a]+pair;
            }
        }
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
            acc[a]=acc[a]+__shfl_xor(acc[a],2,32);
            acc[a]=acc[a]+__shfl_xor(acc[a],4,32);
            if(c==0U)tile[m][group+a][out%32U]=acc[a];
        }
        }
    }
    __syncthreads();
    for(unsigned group=0;group<count;group+=G) {
        if constexpr(!A8Down) {
#pragma unroll
            for(unsigned a=0;a<G;++a)if(group+a<count && c==0U) {
                const auto r=csr.rows[begin+group+a],slot=csr.slots[begin+group+a];
                const float g=tile[0][group+a][out%32U],u=tile[1][group+a][out%32U];
                const float silu=(g/(1.0F+expf(-g)))*u;
                view.output[r][(slot*2U)*outputs+out]=silu;view.output[r][(slot*2U+1U)*outputs+out]=u;
                if(nonfinite(g)||nonfinite(u)||nonfinite(silu))atomicOr(view.status[r],projection_nonfinite);
            }
        }
        if constexpr(A8Down) {
            // Serial down_activation_quantize for group blockIdx.x of each staged
            // (row,slot): same lane = feature, collectives and fail-closed writes.
            // One wave per staged (row, slot): rows are independent, each keeps the serial quantizer.
            __syncthreads();
            {
                for(unsigned a=wave;a<G;a+=8U)if(group+a<count) {
                    const auto r=csr.rows[begin+group+a],slot=csr.slots[begin+group+a];
                    const unsigned feature=blockIdx.x*32U+lane,at=slot*2U*outputs+feature;
                    const float g=tile[0][group+a][lane],u=tile[1][group+a][lane];
                    const float hv=(g/(1.0F+expf(-g)))*u;
                    if constexpr(a8_float_witness)view.output[r][at+outputs]=u;
                    const unsigned bad=static_cast<unsigned>(__ballot(!isfinite(g)||!isfinite(u)||!isfinite(hv)));
                    if(bad!=0){if constexpr(a8_float_witness)view.output[r][at]=g;if(lane==0)atomicOr(view.status[r],projection_nonfinite);continue;}
                    float x=fabsf(hv);
                    for(int stride=16;stride!=0;stride/=2) x=fmaxf(x,__shfl_xor(x,stride,32));
                    const bool tiny=x>0.0F && x<0x1p-119F;
                    const float delta=x==0.0F || tiny?1.0F:divide_rne(x,127.0F);
                    const float rounded=tiny?0.0F:rintf(divide_rne(hv,delta));
                    const int code=static_cast<int>(fminf(127.0F,fmaxf(-127.0F,rounded)));
                    int sum=code;
                    for(int stride=16;stride!=0;stride/=2) sum+=__shfl_xor(sum,stride,32);
                    if constexpr(a8_float_witness)view.output[r][at]=hv;
                    view.down_codes[r][slot*outputs+feature]=static_cast<signed char>(code);
                    if(lane==0){view.down_deltas[r][slot*(outputs/32U)+blockIdx.x]=delta;view.down_sums[r][slot*(outputs/32U)+blockIdx.x]=sum;}
                }
            }
        }
    }
}

// Serial down_rawdots (Q5_1 s8xu5 / Q8_0 s8xs8 A8G32) per CSR batch: each
// lane decodes its block words once and runs every staged row's chain with
// the serial lane/group/tree order. Writes the incumbent raw slot dots. A
// failing block (0,0) folds all row statuses into the summary.
template<unsigned Rows,bool Q51,class View=DeviceRows>
__global__ __launch_bounds__(256) void down_window(const unsigned char* weights,View view,DeviceCsr csr,
    unsigned rows,unsigned hidden,unsigned width) {
    unsigned failure=csr.summary[0];
    for(unsigned r=0;r<rows;++r)failure|=*view.status[r];
    if(failure){if(blockIdx.x==0U&&blockIdx.y==0U&&threadIdx.x==0U)csr.summary[0]=failure;return;}
    if(blockIdx.y>=csr.summary[2])return;
    const auto begin=csr.begins[blockIdx.y],count=csr.begins[blockIdx.y+1U]-begin,expert=csr.experts[blockIdx.y];
    __shared__ __align__(16) signed char codes[Rows][max_rows];
    __shared__ float deltas[Rows][max_rows/32U];
    __shared__ int sums[Rows][max_rows/32U];
    const unsigned groups=width/32U;
#pragma unroll
    for(unsigned a=0;a<Rows;++a)if(a<count) {
        const auto r=csr.rows[begin+a],slot=csr.slots[begin+a];
        for(unsigned i=16U*threadIdx.x;i<width;i+=4096U)
            *reinterpret_cast<int4*>(codes[a]+i)=*reinterpret_cast<const int4*>(view.down_codes[r]+slot*width+i);
        for(unsigned i=threadIdx.x;i<groups;i+=256U){deltas[a][i]=view.down_deltas[r][slot*groups+i];sums[a][i]=view.down_sums[r][slot*groups+i];}
    }
    __syncthreads();
    const unsigned lane=threadIdx.x&31U,owner=lane&3U;
    const unsigned row=blockIdx.x*64U+(threadIdx.x/32U)*8U+lane/4U;
    constexpr unsigned block_bytes=Q51?24U:34U;
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*groups*block_bytes;
    float acc[Rows]={};
    // All of a lane's weight blocks (at most max_rows/128) are requested before the first product: one load
    // followed by a full wait per group left a single block in flight per wave. Same words, same group order.
    constexpr unsigned max_steps=max_rows/128U;
    struct alignas(4) Raw {unsigned char bytes[block_bytes+(4U-block_bytes%4U)%4U];};
    Raw raw[max_steps];
#pragma unroll
    for(unsigned step=0;step<max_steps;++step) {
        const unsigned group=min(owner+4U*step,groups-1U);
        __builtin_memcpy(raw[step].bytes,row_weights+group*block_bytes,block_bytes);
    }
#pragma unroll
    for(unsigned step=0;step<max_steps;++step) {
        const unsigned group=owner+4U*step;
        if(group>=groups)break;
        const auto* packed=raw[step].bytes;
        unsigned words[8];
#pragma unroll
        for(unsigned word=0;word<8U;++word)words[word]=Q51?down_q51_word(packed,word*4U):down_u32(packed+2U+word*4U);
        const float d=__half2float(__ushort_as_half(static_cast<unsigned short>(down_u16(packed))));
        const float m=Q51?__half2float(__ushort_as_half(static_cast<unsigned short>(down_u16(packed+2U)))):0.0F;
#pragma unroll
        for(unsigned a=0;a<Rows;++a)if(a<count) {
            const auto* image=reinterpret_cast<const int*>(codes[a]+group*32U);
            int integer=0;
#pragma unroll
            for(unsigned word=0;word<8U;++word) {
                if constexpr(Q51) integer=dot(image[word],words[word],integer);
                else integer=STRIX_HIP_SUDOT4(true,image[word],true,static_cast<int>(words[word]),integer,false);
            }
            const float first=d*static_cast<float>(integer);
            float combined=first;
            if constexpr(Q51) {
                const float correction=m*static_cast<float>(sums[a][group]);
                combined=first+correction;
            }
            const float contribution=deltas[a][group]*combined;
            acc[a]=acc[a]+contribution;
        }
    }
#pragma unroll
    for(unsigned a=0;a<Rows;++a)if(a<count) {
        acc[a]=acc[a]+strix::hip_wave32_dpp::xor32(acc[a], 1);
        acc[a]=acc[a]+strix::hip_wave32_dpp::xor32(acc[a], 2);
        if(owner==0U)view.rawdots[csr.rows[begin+a]][csr.slots[begin+a]*hidden+row]=acc[a];
    }
}
// GSQ-RCO Q2_0 window forms: project_q20 / down_rawdots_q20 lane arithmetic per (row, slot), shared
// weight loads per CSR batch, then project_window's A8 down quantizer epilogue (identical bytes).
__device__ __forceinline__ unsigned q20_word(unsigned byte) {
    return (byte|(byte<<6U)|(byte<<12U)|(byte<<18U))&0x03030303U;
}
__device__ __forceinline__ unsigned q20_u16(const unsigned char* p) {
    return static_cast<unsigned>(p[0])|(static_cast<unsigned>(p[1])<<8U);
}
struct Q20Group { unsigned w[8]; float d; };
__device__ __forceinline__ Q20Group q20_load(const unsigned char* block,unsigned half) {
    Q20Group x;
    const auto* codes=block+2U+half*8U;
#pragma unroll
    for(unsigned i=0;i<4U;++i){const unsigned v=q20_u16(codes+2U*i);x.w[2U*i]=q20_word(v&255U);x.w[2U*i+1U]=q20_word(v>>8U);}
    x.d=__half2float(__ushort_as_half(static_cast<unsigned short>(q20_u16(block))));
    return x;
}
__device__ __forceinline__ float q20_apply(const Q20Group& x,const int* a,int sum,float delta) {
    int integer=dot(a[0],x.w[0],0);
#pragma unroll
    for(unsigned i=1;i<8U;++i)integer=dot(a[i],x.w[i],integer);
    const float scaled=x.d*static_cast<float>(integer-sum);
    return delta*scaled;
}
template<unsigned G,class View=DeviceRows>
__global__ __launch_bounds__(256) void project_window_q20(const unsigned char* gate,const unsigned char* up,View view,DeviceCsr csr,
    unsigned rows,unsigned hidden,unsigned outputs) {
    unsigned failure=csr.summary[0];
    for(unsigned r=0;r<rows;++r)failure|=*view.status[r];
    if((failure&~projection_nonfinite)||blockIdx.y>=csr.summary[2])return;
    const auto begin=csr.begins[blockIdx.y],count=csr.begins[blockIdx.y+1U]-begin,expert=csr.experts[blockIdx.y];
    __shared__ __align__(16) signed char local_codes[G][max_hidden];
    __shared__ __align__(16) float local_deltas[G][max_hidden/32U];
    __shared__ __align__(16) int local_sums[G][max_hidden/32U];
    __shared__ float tile[2][G][32];
    const unsigned lane=threadIdx.x&31U,c=lane&7U,wave=threadIdx.x/32U;
    const unsigned out=blockIdx.x*32U+wave*4U+lane/8U,groups=hidden/32U;
    const auto offset=(static_cast<unsigned long long>(expert)*outputs+out)*(hidden/64U)*18U;
    for(unsigned group=0;group<count;group+=G) {
        if(group)__syncthreads();
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
            const auto r=csr.rows[begin+group+a];
            for(unsigned i=16U*threadIdx.x;i<hidden;i+=4096U)
                *reinterpret_cast<int4*>(local_codes[a]+i)=*reinterpret_cast<const int4*>(view.codes[r]+i);
            for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U){local_deltas[a][i]=view.deltas[r][i];local_sums[a][i]=view.sums[r][i];}
        }
        __syncthreads();
        float acc[2][G]={};
#pragma unroll
        for(unsigned m=0;m<2U;++m) {
            const unsigned char* w=(m==0U?gate:up)+offset;
#pragma unroll 1
            for(unsigned g=c;g<groups;g+=8U) {
                const auto x=q20_load(w+(g/2U)*18U,g&1U);
#pragma unroll
                for(unsigned a=0;a<G;++a)if(group+a<count) {
                    const float value=q20_apply(x,reinterpret_cast<const int*>(local_codes[a]+g*32U),local_sums[a][g],local_deltas[a][g]);
                    acc[m][a]=acc[m][a]+value;
                }
            }
        }
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
#pragma unroll
            for(unsigned m=0;m<2U;++m){acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 1);acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 2);
                acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 4);}
            if(c==0U){tile[0][a][out%32U]=acc[0][a];tile[1][a][out%32U]=acc[1][a];}
        }
        __syncthreads();
        for(unsigned a=wave;a<G;a+=8U)if(group+a<count) {
            const auto r=csr.rows[begin+group+a],slot=csr.slots[begin+group+a];
            const unsigned feature=blockIdx.x*32U+lane,at=slot*2U*outputs+feature;
            const float g=tile[0][a][lane],u=tile[1][a][lane];
            const float hv=(g/(1.0F+expf(-g)))*u;
            if constexpr(a8_float_witness)view.output[r][at+outputs]=u;
            const unsigned bad=static_cast<unsigned>(__ballot(!isfinite(g)||!isfinite(u)||!isfinite(hv)));
            if(bad!=0){if constexpr(a8_float_witness)view.output[r][at]=g;if(lane==0)atomicOr(view.status[r],projection_nonfinite);continue;}
            float x=fabsf(hv);
            for(int stride=16;stride!=0;stride/=2) x=fmaxf(x,strix::hip_wave32_dpp::xor32(x, stride));
            const bool tiny=x>0.0F && x<0x1p-119F;
            const float delta=x==0.0F || tiny?1.0F:divide_rne(x,127.0F);
            const float rounded=tiny?0.0F:rintf(divide_rne(hv,delta));
            const int code=static_cast<int>(fminf(127.0F,fmaxf(-127.0F,rounded)));
            int sum=code;
            for(int stride=16;stride!=0;stride/=2) sum+=strix::hip_wave32_dpp::xor32(sum, stride);
            if constexpr(a8_float_witness)view.output[r][at]=hv;
            view.down_codes[r][slot*outputs+feature]=static_cast<signed char>(code);
            if(lane==0){view.down_deltas[r][slot*(outputs/32U)+blockIdx.x]=delta;view.down_sums[r][slot*(outputs/32U)+blockIdx.x]=sum;}
        }
    }
}
template<unsigned Rows,class View=DeviceRows>
__global__ __launch_bounds__(256) void down_window_q20(const unsigned char* weights,View view,DeviceCsr csr,
    unsigned rows,unsigned hidden,unsigned width) {
    unsigned failure=csr.summary[0];
    for(unsigned r=0;r<rows;++r)failure|=*view.status[r];
    if(failure){if(blockIdx.x==0U&&blockIdx.y==0U&&threadIdx.x==0U)csr.summary[0]=failure;return;}
    if(blockIdx.y>=csr.summary[2])return;
    const auto begin=csr.begins[blockIdx.y],count=csr.begins[blockIdx.y+1U]-begin,expert=csr.experts[blockIdx.y];
    __shared__ __align__(16) signed char codes[Rows][max_rows];
    __shared__ float deltas[Rows][max_rows/32U];
    __shared__ int sums[Rows][max_rows/32U];
    const unsigned groups=width/32U;
#pragma unroll
    for(unsigned a=0;a<Rows;++a)if(a<count) {
        const auto r=csr.rows[begin+a],slot=csr.slots[begin+a];
        for(unsigned i=16U*threadIdx.x;i<width;i+=4096U)
            *reinterpret_cast<int4*>(codes[a]+i)=*reinterpret_cast<const int4*>(view.down_codes[r]+slot*width+i);
        for(unsigned i=threadIdx.x;i<groups;i+=256U){deltas[a][i]=view.down_deltas[r][slot*groups+i];sums[a][i]=view.down_sums[r][slot*groups+i];}
    }
    __syncthreads();
    const unsigned lane=threadIdx.x&31U,owner=lane&3U;
    const unsigned row=blockIdx.x*64U+(threadIdx.x/32U)*8U+lane/4U;
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*(width/64U)*18U;
    float acc[Rows]={};
#pragma unroll 1
    for(unsigned group=owner;group<groups;group+=4U) {
        const auto x=q20_load(row_weights+(group/2U)*18U,group&1U);
#pragma unroll
        for(unsigned a=0;a<Rows;++a)if(a<count) {
            const float contribution=q20_apply(x,reinterpret_cast<const int*>(codes[a]+group*32U),sums[a][group],deltas[a][group]);
            acc[a]=acc[a]+contribution;
        }
    }
#pragma unroll
    for(unsigned a=0;a<Rows;++a)if(a<count) {
        acc[a]=acc[a]+strix::hip_wave32_dpp::xor32(acc[a], 1);
        acc[a]=acc[a]+strix::hip_wave32_dpp::xor32(acc[a], 2);
        if(owner==0U)view.rawdots[csr.rows[begin+a]][csr.slots[begin+a]*hidden+row]=acc[a];
    }
}
template<class View> struct WmmaWindowView : View {
    CsrRows csr;
    unsigned window_rows;
    bool quantize_down;
};
template<class T> __device__ __forceinline__ T* at(T* const* v,unsigned r) {
    return v[r];
}
template<class T> __device__ __forceinline__ T* at(StridedRows<T> v,unsigned r) {
    return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(v.base)+static_cast<unsigned long long>(r)*v.stride);
}
// Stable assignment CSR: shared packed-assignment planner, runtime experts/top-k, no shared expert.
struct PrefillCsrPolicy {
    static constexpr unsigned kExperts=512U,kTopK=10U,kThreads=1024U,kAssignmentsPerWave=64U;
    static constexpr unsigned kCountLimit=65535U,kHistogramBins=8U,kInvalid=invalid_route;
    using View=PrefillRows;
    __device__ __forceinline__ static const auto& tables(const View& v){return v.csr;}
    __device__ __forceinline__ static const unsigned* routes(const View& v,unsigned r){return at(v.routes,r);}
    __device__ __forceinline__ static unsigned expert(const View& v,unsigned r,unsigned s){return at(v.routes,r)[s];}
    __device__ __forceinline__ static unsigned status(const View& v,unsigned r){return *at(v.status,r);}
    // RoutePrune: a pruned assignment carries weight 0 (moe_core/route_prune.hpp).
    __device__ __forceinline__ static bool kept(const View& v,unsigned r,unsigned s){return at(v.route_weights,r)[s]!=0.0F;}
    template<bool Certificate>
    __device__ __forceinline__ static bool invalid(const View& v,unsigned r,unsigned s,unsigned e,unsigned experts,bool& unsafe) {
        if constexpr(Certificate) {
            const float weight=at(v.route_weights,r)[s];
            unsafe|=(__float_as_uint(weight)&0x7fffffffU)>0x3f800000U;
            return e>=experts||!isfinite(weight);
        } else {
            (void)unsafe;
            return e>=experts||!isfinite(at(v.route_weights,r)[s]);
        }
    }
    __device__ __forceinline__ static void certificate(const View& v){atomicOr(v.unsafe,1U);}
    __device__ __forceinline__ static void failure(const View& v,unsigned t,unsigned bits,unsigned count,unsigned rows) {
        if(t<32U)v.csr.summary[t]=t==0U?bits:t==3U?count:t==6U?rows:t==7U?1U:0U;
    }
    __device__ __forceinline__ static void summary(const View& v,unsigned t,unsigned status,unsigned touched,unsigned batches,
        unsigned count,unsigned duplicates,unsigned maximum,unsigned rows,const unsigned* hist) {
        if(t<32U)v.csr.summary[t]=t==0U?status:t==1U?touched:t==2U?batches:t==3U?count:t==4U?duplicates:t==5U?maximum:
            t==6U?rows:t==7U?1U:t>=8U&&t<24U?hist[t-8U]:0U;
    }
};
using PrefillCsrPlan=::strix::moe_core::device_plan::PackedPlan<PrefillCsrPolicy>;
// project_window over strided prefill rows: same per-(row,slot) lane arithmetic,
// staging, chains and A8 down quantizer epilogue. Grid x = CSR batch (runs of one
// expert are adjacent, so their weight slices hit L2), y = 32-output tile.
template<unsigned G,bool Q5K,unsigned Chunk=max_hidden/256U>
__global__ __launch_bounds__(256) void project_quantized_prefill(const unsigned char* gate,const unsigned char* up,PrefillRows view,
    unsigned hidden,unsigned outputs) {
    const auto& csr=view.csr;
    if((csr.summary[0]&~projection_nonfinite)||blockIdx.x>=csr.summary[2])return;
    const unsigned tile_index=blockIdx.y;
    const auto begin=csr.begins[blockIdx.x],count=csr.begins[blockIdx.x+1U]-begin,expert=csr.experts[blockIdx.x];
    __shared__ __align__(16) signed char local_codes[G][max_hidden];
    __shared__ __align__(16) float local_deltas[G][max_hidden/32U];
    __shared__ __align__(16) int local_sums[G][max_hidden/32U];
    __shared__ float tile[2][G][32];
    const unsigned lane=threadIdx.x&31U,c=lane&7U,p=c/2U,h=c&1U,wave=threadIdx.x/32U;
    const unsigned out=tile_index*32U+wave*4U+lane/8U,blocks=hidden/256U;
    constexpr unsigned block_bytes=Q5K?176U:144U;
    const auto offset=(static_cast<unsigned long long>(expert)*outputs+out)*blocks*block_bytes;
    const unsigned g0=2U*p,g1=g0+1U;
    constexpr unsigned max_blocks=max_hidden/256U;
    for(unsigned group=0;group<count;group+=G) {
        if(group)__syncthreads();
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
            const auto r=csr.rows[begin+group+a];
            const auto* codes=at(view.codes,r);const auto* deltas=at(view.deltas,r);const auto* sums=at(view.sums,r);
            for(unsigned i=16U*threadIdx.x;i<hidden;i+=4096U)
                *reinterpret_cast<int4*>(local_codes[a]+i)=*reinterpret_cast<const int4*>(codes+i);
            for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U){local_deltas[a][i]=deltas[i];local_sums[a][i]=sums[i];}
        }
        __syncthreads();
        float acc[2][G]={};
#pragma unroll
        for(unsigned m=0;m<2U;++m) {
            const unsigned char* w=(m==0U?gate:up)+offset;
            if constexpr(Q5K) {
#pragma unroll 1
                for(unsigned b=0;b<blocks;++b) {
                    const auto* packed=w+b*176U;
                    const uint4 hd=*reinterpret_cast<const uint4*>(packed);
                    const uint4 q=*reinterpret_cast<const uint4*>(packed+48U+c*16U);
                    const uint4 qh=*reinterpret_cast<const uint4*>(packed+16U+h*16U);
#pragma unroll
                    for(unsigned a=0;a<G;++a)if(group+a<count) {
                        const int4 a0=*reinterpret_cast<const int4*>(local_codes[a]+b*256U+p*64U+h*16U);
                        const int4 a1=*reinterpret_cast<const int4*>(local_codes[a]+b*256U+p*64U+32U+h*16U);
                        const float pair=paired_q5k(hd,q,qh,p,a0,a1,local_sums[a][b*8U+g0],local_sums[a][b*8U+g1],
                            local_deltas[a][b*8U+g0],local_deltas[a][b*8U+g1]);
                        acc[m][a]=acc[m][a]+pair;
                    }
                }
            } else {
#pragma unroll
                for(unsigned first=0;first<max_blocks;first+=Chunk) {
                uint4 hd[Chunk],q[Chunk];
#pragma unroll
                for(unsigned i=0;i<Chunk;++i)if(first+i<blocks) {
                    const unsigned b=first+i;
                    hd[i]=*reinterpret_cast<const uint4*>(w+b*144U);q[i]=*reinterpret_cast<const uint4*>(w+b*144U+16U+c*16U);
                }
#pragma unroll
                for(unsigned i=0;i<Chunk;++i)if(first+i<blocks) {
                    const unsigned b=first+i;
                    const auto k=coefficient(hd[i],q[i],p);
#pragma unroll
                    for(unsigned a=0;a<G;++a)if(group+a<count) {
                        const int4 a0=*reinterpret_cast<const int4*>(local_codes[a]+b*256U+p*64U+h*16U);
                        const int4 a1=*reinterpret_cast<const int4*>(local_codes[a]+b*256U+p*64U+32U+h*16U);
                        const float pair=paired(k,a0,a1,local_sums[a][b*8U+g0],local_sums[a][b*8U+g1],
                            local_deltas[a][b*8U+g0],local_deltas[a][b*8U+g1]);
                        acc[m][a]=acc[m][a]+pair;
                    }
                }
                }
            }
        }
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
#pragma unroll
            for(unsigned m=0;m<2U;++m){acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 2);acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 4);}
            if(c==0U){tile[0][a][out%32U]=acc[0][a];tile[1][a][out%32U]=acc[1][a];}
        }
        // Serial down_activation_quantize for group tile_index of each staged (row, slot).
        __syncthreads();
        for(unsigned a=wave;a<G;a+=8U)if(group+a<count) {
            const auto r=csr.rows[begin+group+a],slot=csr.slots[begin+group+a];
            float* output=at(view.output,r);
            const unsigned feature=tile_index*32U+lane,at_slot=slot*2U*outputs+feature;
            const float g=tile[0][a][lane],u=tile[1][a][lane];
            const float hv=(g/(1.0F+expf(-g)))*u;
            output[at_slot+outputs]=u;
            const unsigned bad=static_cast<unsigned>(__ballot(!isfinite(g)||!isfinite(u)||!isfinite(hv)));
            if(bad!=0){output[at_slot]=g;if(lane==0){atomicOr(at(view.status,r),projection_nonfinite);atomicOr(csr.summary,projection_nonfinite);}continue;}
            float x=fabsf(hv);
            for(int stride=16;stride!=0;stride/=2) x=fmaxf(x,strix::hip_wave32_dpp::xor32(x, stride));
            const bool tiny=x>0.0F && x<0x1p-119F;
            const float delta=x==0.0F || tiny?1.0F:divide_rne(x,127.0F);
            const float rounded=tiny?0.0F:rintf(divide_rne(hv,delta));
            const int code=static_cast<int>(fminf(127.0F,fmaxf(-127.0F,rounded)));
            int sum=code;
            for(int stride=16;stride!=0;stride/=2) sum+=strix::hip_wave32_dpp::xor32(sum, stride);
            output[at_slot]=hv;
            at(view.down_codes,r)[slot*outputs+feature]=static_cast<signed char>(code);
            if(lane==0){at(view.down_deltas,r)[slot*(outputs/32U)+tile_index]=delta;at(view.down_sums,r)[slot*(outputs/32U)+tile_index]=sum;}
        }
    }
}
// Q2_0 prefill (dot4 form): project_window_q20 / down_window_q20 arithmetic per (row, slot) over the
// strided prefill rows; grid x = CSR batch, y = 32-output (gate/up) or 64-row (down) tile.
template<unsigned G>
__global__ __launch_bounds__(256) void project_quantized_prefill_q20(const unsigned char* gate,const unsigned char* up,PrefillRows view,
    unsigned hidden,unsigned outputs) {
    const auto& csr=view.csr;
    if((csr.summary[0]&~projection_nonfinite)||blockIdx.x>=csr.summary[2])return;
    const unsigned tile_index=blockIdx.y;
    const auto begin=csr.begins[blockIdx.x],count=csr.begins[blockIdx.x+1U]-begin,expert=csr.experts[blockIdx.x];
    __shared__ __align__(16) signed char local_codes[G][max_hidden];
    __shared__ __align__(16) float local_deltas[G][max_hidden/32U];
    __shared__ __align__(16) int local_sums[G][max_hidden/32U];
    __shared__ float tile[2][G][32];
    const unsigned lane=threadIdx.x&31U,c=lane&7U,wave=threadIdx.x/32U;
    const unsigned out=tile_index*32U+wave*4U+lane/8U,groups=hidden/32U;
    const auto offset=(static_cast<unsigned long long>(expert)*outputs+out)*(hidden/64U)*18U;
    for(unsigned group=0;group<count;group+=G) {
        if(group)__syncthreads();
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
            const auto r=csr.rows[begin+group+a];
            const auto* codes=at(view.codes,r);const auto* deltas=at(view.deltas,r);const auto* sums=at(view.sums,r);
            for(unsigned i=16U*threadIdx.x;i<hidden;i+=4096U)
                *reinterpret_cast<int4*>(local_codes[a]+i)=*reinterpret_cast<const int4*>(codes+i);
            for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U){local_deltas[a][i]=deltas[i];local_sums[a][i]=sums[i];}
        }
        __syncthreads();
        float acc[2][G]={};
#pragma unroll
        for(unsigned m=0;m<2U;++m) {
            const unsigned char* w=(m==0U?gate:up)+offset;
#pragma unroll 1
            for(unsigned g=c;g<groups;g+=8U) {
                const auto x=q20_load(w+(g/2U)*18U,g&1U);
#pragma unroll
                for(unsigned a=0;a<G;++a)if(group+a<count) {
                    const float value=q20_apply(x,reinterpret_cast<const int*>(local_codes[a]+g*32U),local_sums[a][g],local_deltas[a][g]);
                    acc[m][a]=acc[m][a]+value;
                }
            }
        }
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
#pragma unroll
            for(unsigned m=0;m<2U;++m){acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 1);acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 2);
                acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 4);}
            if(c==0U){tile[0][a][out%32U]=acc[0][a];tile[1][a][out%32U]=acc[1][a];}
        }
        __syncthreads();
        for(unsigned a=wave;a<G;a+=8U)if(group+a<count) {
            const auto r=csr.rows[begin+group+a],slot=csr.slots[begin+group+a];
            float* output=at(view.output,r);
            const unsigned feature=tile_index*32U+lane,at_slot=slot*2U*outputs+feature;
            const float g=tile[0][a][lane],u=tile[1][a][lane];
            const float hv=(g/(1.0F+expf(-g)))*u;
            output[at_slot+outputs]=u;
            const unsigned bad=static_cast<unsigned>(__ballot(!isfinite(g)||!isfinite(u)||!isfinite(hv)));
            if(bad!=0){output[at_slot]=g;if(lane==0){atomicOr(at(view.status,r),projection_nonfinite);atomicOr(csr.summary,projection_nonfinite);}continue;}
            float x=fabsf(hv);
            for(int stride=16;stride!=0;stride/=2) x=fmaxf(x,strix::hip_wave32_dpp::xor32(x, stride));
            const bool tiny=x>0.0F && x<0x1p-119F;
            const float delta=x==0.0F || tiny?1.0F:divide_rne(x,127.0F);
            const float rounded=tiny?0.0F:rintf(divide_rne(hv,delta));
            const int code=static_cast<int>(fminf(127.0F,fmaxf(-127.0F,rounded)));
            int sum=code;
            for(int stride=16;stride!=0;stride/=2) sum+=strix::hip_wave32_dpp::xor32(sum, stride);
            output[at_slot]=hv;
            at(view.down_codes,r)[slot*outputs+feature]=static_cast<signed char>(code);
            if(lane==0){at(view.down_deltas,r)[slot*(outputs/32U)+tile_index]=delta;at(view.down_sums,r)[slot*(outputs/32U)+tile_index]=sum;}
        }
    }
}
template<unsigned Rows>
__global__ __launch_bounds__(256) void down_prefill_q20(const unsigned char* weights,PrefillRows view,unsigned hidden,unsigned width) {
    const auto& csr=view.csr;
    if(csr.summary[0]||blockIdx.x>=csr.summary[2])return;
    const auto begin=csr.begins[blockIdx.x],count=csr.begins[blockIdx.x+1U]-begin,expert=csr.experts[blockIdx.x];
    __shared__ __align__(16) signed char codes[Rows][max_rows];
    __shared__ float deltas[Rows][max_rows/32U];
    __shared__ int sums[Rows][max_rows/32U];
    const unsigned groups=width/32U;
    const unsigned lane=threadIdx.x&31U,owner=lane&3U;
    const unsigned row=blockIdx.y*64U+(threadIdx.x/32U)*8U+lane/4U;
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*(width/64U)*18U;
    for(unsigned first=0;first<count;first+=Rows) {
        if(first)__syncthreads();
#pragma unroll
        for(unsigned a=0;a<Rows;++a)if(first+a<count) {
            const auto r=csr.rows[begin+first+a],slot=csr.slots[begin+first+a];
            const auto* down_codes=at(view.down_codes,r)+slot*width;
            const auto* down_deltas=at(view.down_deltas,r)+slot*groups;const auto* down_sums=at(view.down_sums,r)+slot*groups;
            for(unsigned i=16U*threadIdx.x;i<width;i+=4096U)
                *reinterpret_cast<int4*>(codes[a]+i)=*reinterpret_cast<const int4*>(down_codes+i);
            for(unsigned i=threadIdx.x;i<groups;i+=256U){deltas[a][i]=down_deltas[i];sums[a][i]=down_sums[i];}
        }
        __syncthreads();
        float acc[Rows]={};
#pragma unroll 1
        for(unsigned group=owner;group<groups;group+=4U) {
            const auto x=q20_load(row_weights+(group/2U)*18U,group&1U);
#pragma unroll
            for(unsigned a=0;a<Rows;++a)if(first+a<count) {
                const float contribution=q20_apply(x,reinterpret_cast<const int*>(codes[a]+group*32U),sums[a][group],deltas[a][group]);
                acc[a]=acc[a]+contribution;
            }
        }
#pragma unroll
        for(unsigned a=0;a<Rows;++a)if(first+a<count) {
            acc[a]=acc[a]+strix::hip_wave32_dpp::xor32(acc[a], 1);
            acc[a]=acc[a]+strix::hip_wave32_dpp::xor32(acc[a], 2);
            if(owner==0U)at(view.rawdots,csr.rows[begin+first+a])[csr.slots[begin+first+a]*hidden+row]=acc[a];
        }
    }
}
// GSQ IQ window / prefill forms: project_iq / down_rawdots_iq lane arithmetic per (row, slot).
// Bodies are templated on the signed-A8 operand source (src/hip/weight/gsq_sources.hpp); the outer kernels keep the
// numeric type parameter and bind it to its source.
template<class Source,unsigned G,bool Prefill,class View>
__device__ __forceinline__ void project_iq_body(const unsigned char* gate,const unsigned char* up,const View& view,
    const DeviceCsr& csr,unsigned batch,unsigned tile_index,unsigned hidden,unsigned outputs) {
    const auto begin=csr.begins[batch],count=csr.begins[batch+1U]-begin,expert=csr.experts[batch];
    __shared__ __align__(16) signed char local_codes[G][max_hidden];
    __shared__ __align__(16) float local_deltas[G][max_hidden/32U];
    __shared__ float tile[2][G][32];
    const unsigned lane=threadIdx.x&31U,c=lane&7U,wave=threadIdx.x/32U;
    const unsigned out=tile_index*32U+wave*4U+lane/8U,groups=hidden/32U;
    const auto offset=(static_cast<unsigned long long>(expert)*outputs+out)*Source::row_bytes(hidden);
    for(unsigned group=0;group<count;group+=G) {
        if(group)__syncthreads();
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
            const auto r=csr.rows[begin+group+a];
            const signed char* codes;const float* deltas;
            if constexpr(Prefill){codes=at(view.codes,r);deltas=at(view.deltas,r);}else{codes=view.codes[r];deltas=view.deltas[r];}
            for(unsigned i=16U*threadIdx.x;i<hidden;i+=4096U)
                *reinterpret_cast<int4*>(local_codes[a]+i)=*reinterpret_cast<const int4*>(codes+i);
            for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U)local_deltas[a][i]=deltas[i];
        }
        __syncthreads();
        float acc[2][G]={};
#pragma unroll
        for(unsigned m=0;m<2U;++m) {
            const unsigned char* w=(m==0U?gate:up)+offset;
#pragma unroll 1
            for(unsigned g=c;g<groups;g+=8U) {
                const auto x=Source::group(w,g);
#pragma unroll
                for(unsigned a=0;a<G;++a)if(group+a<count) {
                    const float value=Source::apply(x,reinterpret_cast<const int*>(local_codes[a]+g*32U),local_deltas[a][g]);
#if defined(STRIX_WFMT_CAPTURE) && STRIX_WFMT_CAPTURE
                    strix::wfmt_trace::gsq_partial(value);
#endif
                    acc[m][a]=acc[m][a]+value;
                }
            }
        }
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
#pragma unroll
            for(unsigned m=0;m<2U;++m){acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 1);acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 2);
                acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 4);}
            if(c==0U){tile[0][a][out%32U]=acc[0][a];tile[1][a][out%32U]=acc[1][a];}
        }
        __syncthreads();
        for(unsigned a=wave;a<G;a+=8U)if(group+a<count) {
            const auto r=csr.rows[begin+group+a],slot=csr.slots[begin+group+a];
            float* output;unsigned* status;signed char* down_codes;float* down_deltas;int* down_sums;
            if constexpr(Prefill){output=at(view.output,r);status=at(view.status,r);down_codes=at(view.down_codes,r);
                down_deltas=at(view.down_deltas,r);down_sums=at(view.down_sums,r);}
            else{output=view.output[r];status=view.status[r];down_codes=view.down_codes[r];down_deltas=view.down_deltas[r];down_sums=view.down_sums[r];}
            (void)output;   // read only by the witness stores below when the window drops them
            const unsigned feature=tile_index*32U+lane,at_slot=slot*2U*outputs+feature;
            const float g=tile[0][a][lane],u=tile[1][a][lane];
            const float hv=(g/(1.0F+expf(-g)))*u;
            if constexpr(a8_float_witness || Prefill)output[at_slot+outputs]=u;
            const unsigned bad=static_cast<unsigned>(__ballot(!isfinite(g)||!isfinite(u)||!isfinite(hv)));
            if(bad!=0){if constexpr(a8_float_witness || Prefill)output[at_slot]=g;if(lane==0){atomicOr(status,projection_nonfinite);if constexpr(Prefill)atomicOr(csr.summary,projection_nonfinite);}continue;}
            float x=fabsf(hv);
            for(int stride=16;stride!=0;stride/=2) x=fmaxf(x,strix::hip_wave32_dpp::xor32(x, stride));
            const bool tiny=x>0.0F && x<0x1p-119F;
            const float delta=x==0.0F || tiny?1.0F:divide_rne(x,127.0F);
            const float rounded=tiny?0.0F:rintf(divide_rne(hv,delta));
            const int code=static_cast<int>(fminf(127.0F,fmaxf(-127.0F,rounded)));
            int sum=code;
            for(int stride=16;stride!=0;stride/=2) sum+=strix::hip_wave32_dpp::xor32(sum, stride);
            if constexpr(a8_float_witness || Prefill)output[at_slot]=hv;
            down_codes[slot*outputs+feature]=static_cast<signed char>(code);
            if(lane==0){down_deltas[slot*(outputs/32U)+tile_index]=delta;down_sums[slot*(outputs/32U)+tile_index]=sum;}
        }
    }
}
template<std::uint32_t T,unsigned G,class View=DeviceRows>
__global__ __launch_bounds__(256) void project_window_iq(const unsigned char* gate,const unsigned char* up,View view,DeviceCsr csr,
    unsigned rows,unsigned hidden,unsigned outputs) {
    unsigned failure=csr.summary[0];
    for(unsigned r=0;r<rows;++r)failure|=*view.status[r];
    if((failure&~projection_nonfinite)||blockIdx.y>=csr.summary[2])return;
    project_iq_body<::strix::weight::hip::GsqSignedSource<T>,G,false>(gate,up,view,csr,blockIdx.y,blockIdx.x,hidden,outputs);
}
template<std::uint32_t T,unsigned G>
__global__ __launch_bounds__(256) void project_quantized_prefill_iq(const unsigned char* gate,const unsigned char* up,PrefillRows view,
    unsigned hidden,unsigned outputs) {
    const auto& csr=view.csr;
    if((csr.summary[0]&~projection_nonfinite)||blockIdx.x>=csr.summary[2])return;
    const DeviceCsr d{csr.summary,csr.offsets,csr.touched,csr.rows,csr.slots,csr.experts,csr.begins};
    project_iq_body<::strix::weight::hip::GsqSignedSource<T>,G,true>(gate,up,view,d,blockIdx.x,blockIdx.y,hidden,outputs);
}
template<class Source,unsigned Rows,bool Prefill,class View>
__device__ __forceinline__ void down_iq_body(const unsigned char* weights,const View& view,const DeviceCsr& csr,
    unsigned batch,unsigned tile_index,unsigned hidden,unsigned width) {
    const auto begin=csr.begins[batch],count=csr.begins[batch+1U]-begin,expert=csr.experts[batch];
    __shared__ __align__(16) signed char codes[Rows][max_rows];
    __shared__ float deltas[Rows][max_rows/32U];
    const unsigned groups=width/32U;
    const unsigned lane=threadIdx.x&31U,owner=lane&3U;
    const unsigned row=tile_index*64U+(threadIdx.x/32U)*8U+lane/4U;
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*Source::row_bytes(width);
    for(unsigned first=0;first<count;first+=Rows) {
        if(first)__syncthreads();
#pragma unroll
        for(unsigned a=0;a<Rows;++a)if(first+a<count) {
            const auto r=csr.rows[begin+first+a],slot=csr.slots[begin+first+a];
            const signed char* dc;const float* dd;
            if constexpr(Prefill){dc=at(view.down_codes,r)+slot*width;dd=at(view.down_deltas,r)+slot*groups;}
            else{dc=view.down_codes[r]+slot*width;dd=view.down_deltas[r]+slot*groups;}
            for(unsigned i=16U*threadIdx.x;i<width;i+=4096U)
                *reinterpret_cast<int4*>(codes[a]+i)=*reinterpret_cast<const int4*>(dc+i);
            for(unsigned i=threadIdx.x;i<groups;i+=256U)deltas[a][i]=dd[i];
        }
        __syncthreads();
        float acc[Rows]={};
#pragma unroll 1
        for(unsigned group=owner;group<groups;group+=4U) {
            const auto x=Source::group(row_weights,group);
#pragma unroll
            for(unsigned a=0;a<Rows;++a)if(first+a<count) {
                const float contribution=Source::apply(x,reinterpret_cast<const int*>(codes[a]+group*32U),deltas[a][group]);
#if defined(STRIX_WFMT_CAPTURE) && STRIX_WFMT_CAPTURE
                strix::wfmt_trace::gsq_partial(contribution);
#endif
                acc[a]=acc[a]+contribution;
            }
        }
#pragma unroll
        for(unsigned a=0;a<Rows;++a)if(first+a<count) {
            acc[a]=acc[a]+strix::hip_wave32_dpp::xor32(acc[a], 1);
            acc[a]=acc[a]+strix::hip_wave32_dpp::xor32(acc[a], 2);
            if(owner==0U) {
                float* raw;
                if constexpr(Prefill)raw=at(view.rawdots,csr.rows[begin+first+a]);else raw=view.rawdots[csr.rows[begin+first+a]];
                raw[csr.slots[begin+first+a]*hidden+row]=acc[a];
            }
        }
        if constexpr(!Prefill)break;  // window batches hold at most Rows assignments
    }
}
template<std::uint32_t T,unsigned Rows,class View=DeviceRows>
__global__ __launch_bounds__(256) void down_window_iq(const unsigned char* weights,View view,DeviceCsr csr,
    unsigned rows,unsigned hidden,unsigned width) {
    unsigned failure=csr.summary[0];
    for(unsigned r=0;r<rows;++r)failure|=*view.status[r];
    if(failure){if(blockIdx.x==0U&&blockIdx.y==0U&&threadIdx.x==0U)csr.summary[0]=failure;return;}
    if(blockIdx.y>=csr.summary[2])return;
    down_iq_body<::strix::weight::hip::GsqSignedSource<T>,Rows,false>(weights,view,csr,blockIdx.y,blockIdx.x,hidden,width);
}
template<std::uint32_t T,unsigned Rows>
__global__ __launch_bounds__(256) void down_prefill_iq(const unsigned char* weights,PrefillRows view,unsigned hidden,unsigned width) {
    const auto& csr=view.csr;
    if(csr.summary[0]||blockIdx.x>=csr.summary[2])return;
    const DeviceCsr d{csr.summary,csr.offsets,csr.touched,csr.rows,csr.slots,csr.experts,csr.begins};
    down_iq_body<::strix::weight::hip::GsqSignedSource<T>,Rows,true>(weights,view,d,blockIdx.x,blockIdx.y,hidden,width);
}
// down_window over strided prefill rows, Rows staged rows at a time: same lane
// chains, block decode and reduction per (row, slot). Grid x = batch, y = 64-row tile.
template<unsigned Rows,bool Q51>
__global__ __launch_bounds__(256) void down_prefill(const unsigned char* weights,PrefillRows view,unsigned hidden,unsigned width) {
    const auto& csr=view.csr;
    if(csr.summary[0]||blockIdx.x>=csr.summary[2])return;
    const auto begin=csr.begins[blockIdx.x],count=csr.begins[blockIdx.x+1U]-begin,expert=csr.experts[blockIdx.x];
    __shared__ __align__(16) signed char codes[Rows][max_rows];
    __shared__ float deltas[Rows][max_rows/32U];
    __shared__ int sums[Rows][max_rows/32U];
    const unsigned groups=width/32U;
    const unsigned lane=threadIdx.x&31U,owner=lane&3U;
    const unsigned row=blockIdx.y*64U+(threadIdx.x/32U)*8U+lane/4U;
    constexpr unsigned block_bytes=Q51?24U:34U;
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*groups*block_bytes;
    for(unsigned first=0;first<count;first+=Rows) {
        if(first)__syncthreads();
#pragma unroll
        for(unsigned a=0;a<Rows;++a)if(first+a<count) {
            const auto r=csr.rows[begin+first+a],slot=csr.slots[begin+first+a];
            const auto* down_codes=at(view.down_codes,r)+slot*width;
            const auto* down_deltas=at(view.down_deltas,r)+slot*groups;const auto* down_sums=at(view.down_sums,r)+slot*groups;
            for(unsigned i=16U*threadIdx.x;i<width;i+=4096U)
                *reinterpret_cast<int4*>(codes[a]+i)=*reinterpret_cast<const int4*>(down_codes+i);
            for(unsigned i=threadIdx.x;i<groups;i+=256U){deltas[a][i]=down_deltas[i];sums[a][i]=down_sums[i];}
        }
        __syncthreads();
        float acc[Rows]={};
#pragma unroll 1
        for(unsigned group=owner;group<groups;group+=4U) {
            const auto* packed=row_weights+group*block_bytes;
            unsigned words[8];
#pragma unroll
            for(unsigned word=0;word<8U;++word)words[word]=Q51?down_q51_word(packed,word*4U):down_u32(packed+2U+word*4U);
            const float d=__half2float(__ushort_as_half(static_cast<unsigned short>(down_u16(packed))));
            const float m=Q51?__half2float(__ushort_as_half(static_cast<unsigned short>(down_u16(packed+2U)))):0.0F;
#pragma unroll
            for(unsigned a=0;a<Rows;++a)if(first+a<count) {
                const auto* image=reinterpret_cast<const int*>(codes[a]+group*32U);
                int integer=0;
#pragma unroll
                for(unsigned word=0;word<8U;++word) {
                    if constexpr(Q51) integer=dot(image[word],words[word],integer);
                    else integer=STRIX_HIP_SUDOT4(true,image[word],true,static_cast<int>(words[word]),integer,false);
                }
                const float first_term=d*static_cast<float>(integer);
                float combined=first_term;
                if constexpr(Q51) {
                    const float correction=m*static_cast<float>(sums[a][group]);
                    combined=first_term+correction;
                }
                const float contribution=deltas[a][group]*combined;
                acc[a]=acc[a]+contribution;
            }
        }
#pragma unroll
        for(unsigned a=0;a<Rows;++a)if(first+a<count) {
            acc[a]=acc[a]+strix::hip_wave32_dpp::xor32(acc[a], 1);
            acc[a]=acc[a]+strix::hip_wave32_dpp::xor32(acc[a], 2);
            if(owner==0U)at(view.rawdots,csr.rows[begin+first+a])[csr.slots[begin+first+a]*hidden+row]=acc[a];
        }
    }
}
#include "core/lowprec_hip/bound_q4k_a8.hpp"

// Grouped-prefill dot4 kernels for native 68B/group symmetric INT4 g128 (form 0):
// Bit-identical to project_int4_g128 / down_rawdots_int4_g128 and to the iu8 WMMA form above.
template<unsigned G>
__global__ __launch_bounds__(256) void project_prefill_dot4_int4_g128(const unsigned char* gate,const unsigned char* up,
    PrefillRows view,unsigned hidden,unsigned outputs,float swiglu_limit) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    const auto& csr=view.csr;
    if((csr.summary[0]&~projection_nonfinite)||blockIdx.x>=csr.summary[2])return;
    const unsigned tile_index=blockIdx.y;
    const auto begin=csr.begins[blockIdx.x],count=csr.begins[blockIdx.x+1U]-begin,expert=csr.experts[blockIdx.x];
    __shared__ __align__(16) signed char local_codes[G][max_hidden];
    __shared__ __align__(16) float local_deltas[G][max_hidden/32U];
    __shared__ __align__(16) int local_sums[G][max_hidden/32U];
    __shared__ float tile[2][G][32];
    const unsigned lane=threadIdx.x&31U,c=lane&7U,half=c>>2U,sub=c&3U,wave=threadIdx.x/32U;
    const unsigned out=tile_index*32U+wave*4U+lane/8U,groups128=hidden/g128::kGroupSize;
    const auto offset=(static_cast<unsigned long long>(expert)*outputs+out)*groups128*g128::kBlockBytes;
    for(unsigned group=0;group<count;group+=G) {
        if(group)__syncthreads();
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
            const auto r=csr.rows[begin+group+a];
            const auto* codes=at(view.codes,r);const auto* deltas=at(view.deltas,r);const auto* sums=at(view.sums,r);
            for(unsigned i=16U*threadIdx.x;i<hidden;i+=4096U)
                *reinterpret_cast<int4*>(local_codes[a]+i)=*reinterpret_cast<const int4*>(codes+i);
            for(unsigned i=threadIdx.x;i<hidden/32U;i+=256U){local_deltas[a][i]=deltas[i];local_sums[a][i]=sums[i];}
        }
        __syncthreads();
        float acc[2][G]={};
#pragma unroll
        for(unsigned m=0;m<2U;++m) {
            const unsigned char* w=(m==0U?gate:up)+offset;
#pragma unroll 1
            for(unsigned g128_idx=half;g128_idx<groups128;g128_idx+=2U) {
                const auto sg=g128::load_subgroup(w+g128_idx*g128::kBlockBytes,sub);
                const unsigned g32=g128_idx*4U+sub;
#pragma unroll
                for(unsigned a=0;a<G;++a)if(group+a<count) {
                    const float term=g128::group_term_quad(sg,reinterpret_cast<const int*>(local_codes[a]+g32*32U),
                        local_sums[a][g32],local_deltas[a][g32]);
                    acc[m][a]=acc[m][a]+term;
                }
            }
        }
#pragma unroll
        for(unsigned a=0;a<G;++a)if(group+a<count) {
#pragma unroll
            for(unsigned m=0;m<2U;++m) acc[m][a]=acc[m][a]+strix::hip_wave32_dpp::xor32(acc[m][a], 4);
            if(c==0U){tile[0][a][out%32U]=acc[0][a];tile[1][a][out%32U]=acc[1][a];}
        }
        __syncthreads();
        const bool write_output=view.output.base!=nullptr;
        for(unsigned a=wave;a<G;a+=8U)if(group+a<count) {
            const auto r=csr.rows[begin+group+a],slot=csr.slots[begin+group+a];
            float* output=write_output?at(view.output,r):nullptr;
            const unsigned feature=tile_index*32U+lane,at_slot=slot*2U*outputs+feature;
            const float g=tile[0][a][lane],u=tile[1][a][lane];
            const auto clamped=strix::moe::swiglu_clamp(g,u,swiglu_limit);
            const float hv=(clamped.gate/(1.0F+expf(-clamped.gate)))*clamped.up;
            if(write_output)output[at_slot+outputs]=u;
            const unsigned bad=static_cast<unsigned>(__ballot(!isfinite(g)||!isfinite(u)||!isfinite(hv)));
            if(bad!=0U){if(write_output)output[at_slot]=g;if(lane==0U){atomicOr(at(view.status,r),projection_nonfinite);atomicOr(csr.summary,projection_nonfinite);}continue;}
            float x=fabsf(hv);
            for(int stride=16;stride!=0;stride/=2) x=fmaxf(x,strix::hip_wave32_dpp::xor32(x, stride));
            const bool tiny=x>0.0F && x<0x1p-119F;
            const float delta=x==0.0F || tiny?1.0F:divide_rne(x,127.0F);
            const float rounded=tiny?0.0F:rintf(divide_rne(hv,delta));
            const int code=static_cast<int>(fminf(127.0F,fmaxf(-127.0F,rounded)));
            int sum=code;
            for(int stride=16;stride!=0;stride/=2) sum+=strix::hip_wave32_dpp::xor32(sum, stride);
            if(write_output)output[at_slot]=hv;
            at(view.down_codes,r)[slot*outputs+feature]=static_cast<signed char>(code);
            if(lane==0U){at(view.down_deltas,r)[slot*(outputs/32U)+tile_index]=delta;at(view.down_sums,r)[slot*(outputs/32U)+tile_index]=sum;}
        }
    }
}
template<unsigned Rows,bool Round=false,bool Compact=false>
__global__ __launch_bounds__(256) void down_prefill_dot4_int4_g128(const unsigned char* weights,PrefillRows view,
    unsigned hidden,unsigned width) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    const auto& csr=view.csr;
    if(csr.summary[0]||blockIdx.x>=csr.summary[2])return;
    const auto begin=csr.begins[blockIdx.x],count=csr.begins[blockIdx.x+1U]-begin,expert=csr.experts[blockIdx.x];
    __shared__ __align__(16) signed char codes[Rows][c1_max_rows];
    __shared__ __align__(16) float deltas[Rows][c1_max_rows/32U];
    __shared__ __align__(16) int sums[Rows][c1_max_rows/32U];
    const unsigned groups=width/32U,groups128=width/g128::kGroupSize;
    const unsigned lane=threadIdx.x&31U,c=lane&7U,half=c>>2U,sub=c&3U;
    const unsigned row=blockIdx.y*32U+(threadIdx.x/32U)*4U+lane/8U;
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*groups128*g128::kBlockBytes;
    for(unsigned first=0;first<count;first+=Rows) {
        if(first)__syncthreads();
#pragma unroll
        for(unsigned a=0;a<Rows;++a)if(first+a<count) {
            const auto r=csr.rows[begin+first+a],slot=csr.slots[begin+first+a];
            const auto* down_codes=at(view.down_codes,r)+slot*width;
            const auto* down_deltas=at(view.down_deltas,r)+slot*groups;const auto* down_sums=at(view.down_sums,r)+slot*groups;
            for(unsigned i=16U*threadIdx.x;i<width;i+=4096U)
                *reinterpret_cast<int4*>(codes[a]+i)=*reinterpret_cast<const int4*>(down_codes+i);
            for(unsigned i=threadIdx.x;i<groups;i+=256U){deltas[a][i]=down_deltas[i];sums[a][i]=down_sums[i];}
        }
        __syncthreads();
        float acc[Rows]={};
#pragma unroll 1
        for(unsigned g128_idx=half;g128_idx<groups128;g128_idx+=2U) {
            const auto sg=g128::load_subgroup(row_weights+g128_idx*g128::kBlockBytes,sub);
            const unsigned g32=g128_idx*4U+sub;
#pragma unroll
            for(unsigned a=0;a<Rows;++a)if(first+a<count) {
                const float term=g128::group_term_quad(sg,reinterpret_cast<const int*>(codes[a]+g32*32U),
                    sums[a][g32],deltas[a][g32]);
                acc[a]=acc[a]+term;
            }
        }
#pragma unroll
        for(unsigned a=0;a<Rows;++a)if(first+a<count) {
            acc[a]=acc[a]+strix::hip_wave32_dpp::xor32(acc[a], 4);
            if(c==0U) {
                auto* const raw=at(view.rawdots,csr.rows[begin+first+a]);
                const unsigned index=csr.slots[begin+first+a]*hidden+row;
                if constexpr(Compact)
                    ::strix::moe_route_bf16_store(reinterpret_cast<std::uint16_t*>(raw),index,acc[a]);
                else raw[index]=Round?strix::ops::glu::epilogue<strix::ops::glu::Round::bf16>(acc[a],nullptr,row):acc[a];
            }
        }
    }
}

// Fast prefill profile (fast-prefill-f16wmma-v1, form 3): not the A8 contract. Weights are
// dequantized inside the kernels to FP16 (the FP32 value d*sc*q - dm*m, Q5_1 d*q + m, Q8_0 d*q,
// rounded once to nearest), activations are FP16, and v_wmma_f32_16x16x16_f16 accumulates over
// the whole K in FP32, with no per-group epilogue. Activations carry a power-of-two scale per
// row that puts the row's largest magnitude in [2^13, 2^14): exact for every value that stays
// normal (29 binades below the maximum) and undone exactly on the FP32 sums. Input x: one scale
// per prompt row (f16_prefill_prologue); h = silu(g)*u: gate/up writes it in FP32 and the largest |h|
// of each (row, slot), and down scales and rounds it while staging. A CSR batch holds at most 64
// assignments of one expert (M tile 64; waves whose 16 rows are all past the batch skip their
// WMMAs). Each (row, output) sums its K steps in the same order whatever batch it lands in, so
// results do not depend on the batch composition. A non-finite g, u or h fails the row closed
// (status 8), as the A8 quantizer does; down writes the raw slot dots of the unchanged merge.
// Scratch: the A8 views the profile does not use: sums[r][0] = the x scale exponent,
// down_sums[r][slot] = bits of max |h|, intermediates[r][slot*2*outputs + o] = h.
typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
constexpr unsigned f16_batch=64U,f16_pitch=72U; // M tile rows; LDS row pitch in halves (K step 64 + 8)
__device__ __forceinline__ unsigned f16_pair(float a,float b) {
    const _Float16 x=static_cast<_Float16>(a),y=static_cast<_Float16>(b);
    return static_cast<unsigned>(__builtin_bit_cast(unsigned short,x))|static_cast<unsigned>(__builtin_bit_cast(unsigned short,y))<<16U;
}
// Exponent s with peak * 2^s in [2^13, 2^14) (0 for a zero or non-finite max), clamped so 2^s and
// 2^-s are normal FP32 values.
__device__ __forceinline__ int f16_exponent(float peak) {
    if(!(peak>0.0F)||!isfinite(peak))return 0;
    int e;(void)frexpf(peak,&e); // peak in [2^(e-1), 2^e)
    return min(120,max(-120,14-e));
}
// 8 BF16 (one uint4) times scale as 8 FP16.
__device__ __forceinline__ uint4 f16_from_bf16(uint4 v,float scale) {
    const auto lo=[&](unsigned w){return __uint_as_float(w<<16U)*scale;};
    const auto hi=[&](unsigned w){return __uint_as_float(w&0xffff0000U)*scale;};
    return {f16_pair(lo(v.x),hi(v.x)),f16_pair(lo(v.y),hi(v.y)),f16_pair(lo(v.z),hi(v.z)),f16_pair(lo(v.w),hi(v.w))};
}
// 8 FP32 (the bits in two uint4) times scale as 8 FP16.
__device__ __forceinline__ uint4 f16_from_f32(uint4 a,uint4 b,float scale) {
    const auto x=[&](unsigned w){return __uint_as_float(w)*scale;};
    return {f16_pair(x(a.x),x(a.y)),f16_pair(x(a.z),x(a.w)),f16_pair(x(b.x),x(b.y)),f16_pair(x(b.z),x(b.w))};
}
// The four unsigned bytes of w as a*byte + b (one FP32 rounding), rounded to two FP16 pairs.
#include "moe_core/qwen_k_scalar_decode.inc"

// The four signed bytes of w times a, as two FP16 pairs.
__device__ __forceinline__ uint2 f16_scaled_s8(unsigned w,float a) {
    const int s=static_cast<int>(w);
    const float v0=a*static_cast<float>((s<<24)>>24),v1=a*static_cast<float>((s<<16)>>24);
    const float v2=a*static_cast<float>((s<<8)>>24),v3=a*static_cast<float>(s>>24);
    return {f16_pair(v0,v1),f16_pair(v2,v3)};
}
// Prologue of the FP16 forms, one CTA per prompt row: the A8 prologue's clear, route checks and
// row status, the row's input scale exponent and zeroed max |h| words. No A8 quantizer: a
// non-finite input reaches g and u and fails the row in the gate/up epilogue (status 8).
// a16 (MoE tune bit 4, else null): also the row's scaled FP16 image (f16_from_bf16 with the row's
// scale, the values gate/up would stage), so gate/up converts each prompt row once instead of once
// per (slot, output tile).
// H32 (A16 trait of the H32 kernels, tune bit 16): the image holds the row's values in the pack basis, i.e. exactly the
// halves project_quantized_prefill_f16g<201> stages without the image: the same K32 butterfly (moe_core::h32::butterfly
// over the same 8-value fragments and lane pairs), the same scale 2^(e - 1) and the same f16_pair rounding, once per row
// instead of once per (slot, output tile). hidden % 256 == 0: every group of four lanes is active together.
template<bool H32=false,bool ClearDownMax=true>
__global__ __launch_bounds__(256) void f16_prefill_prologue(PrefillRows v,unsigned hidden,unsigned top_k,unsigned experts,
    unsigned clear_words,uint4* a16) {
    const unsigned r=blockIdx.x,t=threadIdx.x;
    __shared__ unsigned route_bits;
    __shared__ int row_exponent;
    __shared__ float wave_max[8];
    if(t==0U)route_bits=0U;
    float* clear=at(v.clear,r);
    for(unsigned i=t;i<clear_words;i+=256U)clear[i]=0.0F;
    __syncthreads();
    if(t<top_k&&(at(v.routes,r)[t]>=experts||!isfinite(at(v.route_weights,r)[t])))atomicOr(&route_bits,invalid_route);
    if constexpr(ClearDownMax) if(t<top_k)at(v.down_sums,r)[t]=0;
    const auto* x=reinterpret_cast<const unsigned short*>(at(v.input,r));
    float m=0.0F;
    for(unsigned k=t;k<hidden;k+=256U)m=fmaxf(m,fabsf(__uint_as_float(static_cast<unsigned>(x[k])<<16U)));
    for(int stride=16;stride!=0;stride/=2)m=fmaxf(m,strix::hip_wave32_dpp::xor32(m, stride));
    if((t&31U)==0U)wave_max[t/32U]=m;
    __syncthreads();
    if(t==0U) {
        for(unsigned w=1;w<8U;++w)m=fmaxf(m,wave_max[w]);
        row_exponent=f16_exponent(m);
        at(v.sums,r)[0]=row_exponent;
        *at(v.status,r)=route_bits;
    }
    if(!a16)return;
    __syncthreads();
    const float scale=ldexpf(1.0F,H32?row_exponent-1:row_exponent);
    const auto* x16=reinterpret_cast<const uint4*>(x);
    uint4* out=a16+static_cast<std::size_t>(r)*(hidden/8U);
    for(unsigned k=t;k<hidden/8U;k+=256U) {
        if constexpr(H32) {
            const uint4 words=x16[k];
            const unsigned packed[4]{words.x,words.y,words.z,words.w};
            float h[8];
#pragma unroll
            for(unsigned q=0;q<4U;++q) {
                h[2U*q]=__uint_as_float(packed[q]<<16U);
                h[2U*q+1U]=__uint_as_float(packed[q]&0xffff0000U);
            }
            moe_core::h32::butterfly(h,(8U*k)%32U);
            out[k]={f16_pair(h[0]*scale,h[1]*scale),f16_pair(h[2]*scale,h[3]*scale),
                    f16_pair(h[4]*scale,h[5]*scale),f16_pair(h[6]*scale,h[7]*scale)};
        } else out[k]=f16_from_bf16(x16[k],scale);
    }
}
// LDS-only barrier: the staged tiles are complete (lgkmcnt) but the next step's global loads stay
// in flight (__syncthreads would also wait for them, as its workgroup fence does).
#include "moe_core/qwen_grouped_tiles.inc"
#include "moe_core/hip_moe_prefill_core2.inc"
// qpf2k core2 bit 6 (gate/up only): one CTA owns two consecutive 128-assignment CSR batches of one expert (256 rows) x
// 64 outputs of gate and up (128 B columns), so each dequantized weight tile serves up to 256 rows; same per-wave tile
// (64 rows x 16 gate + 16 up columns), operands and K order as the base. Otherwise the F16Tile shape.
template<unsigned Tune,unsigned Core> struct F16TileX {
    static constexpr bool Wide=(Core&64U)!=0U;
    static constexpr unsigned Batch=Wide?256U:F16Tile<Tune>::Batch,Columns=Wide?128U:F16Tile<Tune>::Columns;
    static constexpr bool Table=F16Tile<Tune>::Table;
    static constexpr unsigned LTune=Tune;
    static constexpr unsigned Waves=Batch*Columns/2048U,Threads=32U*Waves,Groups=Columns/32U;
    static constexpr unsigned TPC=Threads/Columns,AChunks=Batch*8U/Threads;
};
template<bool Wide> struct f16_qv { using type=uint4; };
template<> struct f16_qv<false> { using type=uint2; };
__device__ __forceinline__ uint2 f16_load8(const void* p){return strix::moe_core::GroupedF16Issue::load8<uint2>(p);}
// The K loop shared by both projections (moe_core/grouped_f16.hpp): two register stages (or one with bit 0).
template<unsigned Tune,class Regs,class Regs1=Regs,class Fetch,class Stage,class Step>
__device__ __forceinline__ void f16_pipeline(unsigned steps,const Fetch& fetch,const Stage& stage,const Step& step_fn) {
    strix::moe_core::GroupedF16Issue::pipeline<(Tune&1U)!=0U,Regs,Regs1>(steps,fetch,stage,step_fn);
}
// HdrReuse: the body's superblock header reuse (hip_moe_f16x_project_body.inc, the STRIX_QPF2K_MOE_HDR mechanism of the
// P1 / DA16 entries): steps s%4 >= 2 keep step s-2's header bytes in the register stage. The K-quant envelope sets it; every
// other launch keeps the default (false: the same code as before the flag existed).
// The 256-row depth-4 core2 form (97) holds four 256-row register stages: it cannot fit the 8-wave budget without spilling,
// so it keeps the HIP default bound (one 16-wave CTA per WGP at its register count).
constexpr unsigned prefill_core2_project_min_waves(unsigned tune,unsigned core){return core==97U?1U:prefill_core2_min_waves(tune,core);}
template<bool Q5K,unsigned Tune,unsigned Core=0U,bool HdrReuse=false,class Tile=F16TileX<Tune,Core>,
         bool Persistent=false,bool CodeImage=false,bool CompactActivation=false>
__global__ __launch_bounds__((Tile::Threads),prefill_core2_project_min_waves(Tune,Core)) void project_quantized_prefill_f16x(const unsigned char* gate,const unsigned char* up,PrefillRows view,
    unsigned hidden,unsigned outputs,std::conditional_t<CodeImage,uint4*,const uint4*> a16) {
    static_assert(!Persistent || (Core == 0U && f16_code_operand<Tile>));
    static_assert(!CodeImage || (Tune == 64U && Core == 0U && f16_code_operand<Tile>));
    static_assert(!CompactActivation || (Core == 0U && !CodeImage && !f16_code_operand<Tile>));
    unsigned worker_batch = blockIdx.y;
    do {
#define STRIX_F16X_BATCH_TILE const unsigned batch=worker_batch,tile=blockIdx.x;
#define STRIX_F16X_LDS(S,R) __shared__ __align__(16) S sb[1]; __shared__ R rows;
#define STRIX_F16X_HDR_REUSE HdrReuse
#define STRIX_F16X_TILE Tile
#define STRIX_F16X_PROJECT_CODE_IMAGE CodeImage
#define STRIX_F16X_PROJECT_COMPACT_ACTIVATION CompactActivation
#include "moe_core/hip_moe_f16x_project_body.inc"
#undef STRIX_F16X_PROJECT_COMPACT_ACTIVATION
#undef STRIX_F16X_PROJECT_CODE_IMAGE
#undef STRIX_F16X_TILE
#undef STRIX_F16X_HDR_REUSE
#undef STRIX_F16X_BATCH_TILE
#undef STRIX_F16X_LDS
        if constexpr (Persistent) { __syncthreads(); worker_batch += gridDim.y; }
    } while (Persistent && worker_batch < view.csr.summary[2]);
}
// Clamp trait entry of the same body (clamped routed experts, e.g. limit 10): h = silu(min(g, L)) * clamp(u, -L, L), the
// non-finite check on the raw g / u. Only the K-quant envelope of enqueue_prefill launches it (with the header reuse above).
template<bool Q5K,unsigned Tune,class Tile=F16TileX<Tune,0U>>
__global__ __launch_bounds__((Tile::Threads),prefill_core2_min_waves(Tune,0U)) void project_quantized_prefill_f16x_clamped(
    const unsigned char* gate,const unsigned char* up,PrefillRows view,unsigned hidden,unsigned outputs,const uint4* a16,float swiglu_limit) {
    constexpr unsigned Core=0U;
#define STRIX_F16X_BATCH_TILE const unsigned batch=blockIdx.y,tile=blockIdx.x;
#define STRIX_F16X_LDS(S,R) __shared__ __align__(16) S sb[1]; __shared__ R rows;
#define STRIX_F16X_SWIGLU_LIMIT swiglu_limit
#define STRIX_F16X_HDR_REUSE true
#define STRIX_F16X_TILE Tile
#include "moe_core/hip_moe_f16x_project_body.inc"
#undef STRIX_F16X_TILE
#undef STRIX_F16X_HDR_REUSE
#undef STRIX_F16X_SWIGLU_LIMIT
#undef STRIX_F16X_BATCH_TILE
#undef STRIX_F16X_LDS
}
STRIX_MOE_PREFILL_SHARED_STATE(inline int& direct_b_override(){static int v=-1;return v;})
inline bool direct_b_requested(){
    static const bool env=strix::envcfg::flag("STRIX_QPF2K_MOE_DIRECT_B", false, strix::EnvFlagMatch::exact);
    return direct_b_override()<0?env:direct_b_override()==1;
}
STRIX_MOE_PREFILL_SHARED_STATE(inline bool& direct_b_ran(){static thread_local bool v=false;return v;})
STRIX_MOE_PREFILL_SHARED_STATE(inline const char*& direct_b_reason(){static thread_local const char* v="off";return v;})
#include "hip_moe_direct_b.inc"
template<bool PairedPlanes>
__global__ __launch_bounds__(32) void direct_b_fragment_probe(const unsigned char* raw,const unsigned char* packed,
    unsigned long long* stats) {
    const unsigned unit=blockIdx.x/(PairedPlanes?2U:1U),matrix_of_wave=blockIdx.x%2U;
    const unsigned lane=threadIdx.x,i=lane%16U,h=lane/16U;
    const auto* prepared=packed+static_cast<std::size_t>(unit*2U+(PairedPlanes?matrix_of_wave:h))*2304U;
    const uint4 head=f16_load(prepared+16U*i);
    const bool fast=__all(QwenKDecodeOps::f16_affine_exact(head.x&65535U,63U*15U,head.x>>16U,63U));
    unsigned long long mismatch=0,first=~0ULL;
    for(unsigned step=0;step<4U;++step)for(unsigned kk=0;kk<4U;++kk) {
        const unsigned group=2U*step+kk/2U;
        const auto q=f16_load(prepared+256U+(group*16U+i)*16U);
        const float d=__half2float(__ushort_as_half(static_cast<unsigned short>(head.x)));
        const float dm=__half2float(__ushort_as_half(static_cast<unsigned short>(head.x>>16U)));
        const float da=d*static_cast<float>(factor(head,group,false)),db=-(dm*static_cast<float>(factor(head,group,true)));
        f16x16 b0,b1;
        if constexpr(PairedPlanes)direct_b_decode_pair(q,h,da,db,fast,b0,b1);
        else direct_b_exchange(direct_b_decode(q,kk&1U,da,db,fast),h,b0,b1);
        for(unsigned which=0;which<(PairedPlanes?1U:2U);++which) {
            const unsigned matrix=PairedPlanes?matrix_of_wave:which;
            // Cast the complete fragment before indexing. A bit_cast directly
            // on an FP16 vector subscript can compile as element 0 for every e.
            typedef unsigned short Bits16 __attribute__((ext_vector_type(16)));
            const Bits16 operand_bits=__builtin_bit_cast(Bits16,(PairedPlanes?(kk&1U):matrix)?b1:b0);
            const auto* original=raw+static_cast<std::size_t>(unit*2U+matrix)*2304U+144U*i;
            const uint4 rh=f16_load(original);
            const float rd=__half2float(__ushort_as_half(static_cast<unsigned short>(rh.x)));
            const float rm=__half2float(__ushort_as_half(static_cast<unsigned short>(rh.x>>16U)));
            const float a=rd*static_cast<float>(factor(rh,group,false)),b=-(rm*static_cast<float>(factor(rh,group,true)));
            for(unsigned e=0;e<16U;++e) {
                const unsigned k=step*64U+kk*16U+e;
                const unsigned code=(original[16U+(k/64U)*32U+k%32U]>>(4U*((k/32U)%2U)))&15U;
                const unsigned short expected=static_cast<unsigned short>(f16_pair(fmaf(a,static_cast<float>(code),b),0.0F));
                const unsigned actual=operand_bits[e];
                mismatch+=expected!=actual;
                if(expected!=actual) {
                    const auto coordinate=((((static_cast<unsigned long long>(unit)*2U+matrix)*16U+i)*2U+h)*16U+step*4U+kk)*16U+e;
                    // One atomic carries both the coordinate and its values:
                    // the first failure stays coherent regardless of CTA order.
                    first=min(first,(coordinate<<32U)|(static_cast<unsigned long long>(expected)<<16U)|actual);
                }
            }
        }
    }
    atomicAdd(stats,mismatch);atomicAdd(stats+1,fast?1ULL:0ULL);atomicAdd(stats+2,fast?0ULL:1ULL);
    atomicMin(stats+3,first);
}
template<bool Q51,unsigned Tune,unsigned Core=0U>
__global__ __launch_bounds__(F16Tile<Tune>::Threads,prefill_core2_min_waves(Tune,Core)) void down_prefill_f16x(const unsigned char* weights,PrefillRows view,unsigned hidden,unsigned width,FuseArgT<Core> fuse) {
#define STRIX_F16X_BATCH_TILE const unsigned batch=blockIdx.y,tile=blockIdx.x;
#define STRIX_F16X_LDS(S,R) __shared__ __align__(16) S sb[1]; __shared__ R rows;
#define STRIX_F16X_DOWN_GUARD if(csr.summary[0]||batch>=csr.summary[2])return;
#include "moe_core/hip_moe_f16x_down_body.inc"
#undef STRIX_F16X_BATCH_TILE
#undef STRIX_F16X_LDS
#undef STRIX_F16X_DOWN_GUARD
}
// The same body without the core2 occupancy pin (the HIP default launch bounds). prefill_core2_min_waves pins core2 at
// tune 82 to 8 waves per SIMD (<= 192 VGPRs: two 16-wave CTAs of 56,832 bytes of LDS per WGP); the deeper prefetch
// (bits 4-5), whole-plane (bit 1) and 256-row (bit 6) values need more and spill there (gfx1151, clang 23: core 49
// 230 VGPRs to 272 bytes of scratch per lane, 33 / 97 80, 145 31, 3 / 7 8). STRIX_QPF2K_MOE_UNPIN=1 (default off)
// launches this instantiation for every pinned core2 value: one CTA per WGP and no scratch instead of two CTAs and the
// spills. Same bits (one body; only register allocation and residency differ). Built under kCapRegisterForms only
// (core/register_schedule.hpp: clang 22 spills the unpinned body more than the pinned one); elsewhere the lever keeps the
// pinned kernel and prints the decline once.
template<bool Q51,unsigned Tune,unsigned Core>
__global__ __launch_bounds__(F16Tile<Tune>::Threads) void down_prefill_f16x_unpinned(const unsigned char* weights,PrefillRows view,unsigned hidden,unsigned width,FuseArgT<Core> fuse) {
#define STRIX_F16X_BATCH_TILE const unsigned batch=blockIdx.y,tile=blockIdx.x;
#define STRIX_F16X_LDS(S,R) __shared__ __align__(16) S sb[1]; __shared__ R rows;
#define STRIX_F16X_DOWN_GUARD if(csr.summary[0]||batch>=csr.summary[2])return;
#include "moe_core/hip_moe_f16x_down_body.inc"
#undef STRIX_F16X_BATCH_TILE
#undef STRIX_F16X_LDS
#undef STRIX_F16X_DOWN_GUARD
}
inline bool prefill_core2_unpin() {
    static const bool on=[]{
        const bool asked=strix::envcfg::flag("STRIX_QPF2K_MOE_UNPIN", false, strix::EnvFlagMatch::exact);
        if(asked&&!strix::core::kCapRegisterForms)
            strix::profile::record_decline(
                {"STRIX_QPF2K_MOE_UNPIN","1","0",strix::profile::DeclineOrigin::backend,{},
                 "core2 down unpinned kernel not built by this compiler (pinned kernel, same bits)"},
                std::cerr);
        return asked&&strix::core::kCapRegisterForms;
    }();
    return on;
}
#include "moe_core/hip_moe_f16x_kquant_down.inc"
// K-quant down trait entry of the same body (Type 12 = Q4_K, 14 = Q6_K; plain schedule, Core 0, no fused merge).
// RoundDots (PrefillRows::rawdots_bf16): each raw slot dot is stored as ops::glu::epilogue<Round::bf16> of the same value.
// A16 (DA16 image trait): copy the batch's 16-bit A image into LDS. The producer uses the same FP16 or BF16
// conversion the plain down would perform, based on the panel's operand.
template<unsigned Type,unsigned Tune,bool RoundDots,bool A16=false,class Tile=F16Tile<Tune>,
         bool CompactDots=false,bool Persistent=false,bool CompactActivation=false>
__global__ __launch_bounds__(Tile::Threads,prefill_core2_min_waves(Tune,0U)) void down_prefill_f16x_kq(const unsigned char* weights,
    PrefillRows view,unsigned hidden,unsigned width,const uint4* image=nullptr) {
    static_assert(!Persistent || f16_code_operand<Tile>);
    static_assert(!CompactActivation || (f16_code_operand<Tile> && !A16 && (Tune&512U)==0U));
    constexpr unsigned Core=0U;
    using KQ=F16xKQuantDown<Type>;
    const FuseArgT<0U> fuse{};
    unsigned worker_batch = blockIdx.y;
    do {
#define STRIX_F16X_BATCH_TILE const unsigned batch=worker_batch,tile=blockIdx.x;
#define STRIX_F16X_LDS(S,R) __shared__ __align__(16) S sb[1]; __shared__ R rows;
#define STRIX_F16X_DOWN_GUARD if(csr.summary[0]||batch>=csr.summary[2])return;
#define STRIX_F16X_DOWN_KQ 1
#define STRIX_F16X_DOWN_ROUND RoundDots
#define STRIX_F16X_DOWN_COMPACT CompactDots
#define STRIX_F16X_DOWN_A16 A16
#define STRIX_F16X_TILE Tile
#define STRIX_F16X_DOWN_COMPACT_ACTIVATION CompactActivation
#include "moe_core/hip_moe_f16x_down_body.inc"
#undef STRIX_F16X_DOWN_COMPACT_ACTIVATION
#undef STRIX_F16X_TILE
#undef STRIX_F16X_DOWN_A16
#undef STRIX_F16X_DOWN_COMPACT
#undef STRIX_F16X_DOWN_ROUND
#undef STRIX_F16X_DOWN_KQ
#undef STRIX_F16X_BATCH_TILE
#undef STRIX_F16X_LDS
#undef STRIX_F16X_DOWN_GUARD
        if constexpr (Persistent) { __syncthreads(); worker_batch += gridDim.y; }
    } while (Persistent && worker_batch < view.csr.summary[2]);
}
#include "moe_core/hip_moe_da16_image_writer.inc"
#include "moe_core/hip_moe_gsq_weights.inc"
#include "moe_core/hip_moe_gsq_f16_prefill.inc"
#include "moe_core/hip_moe_gsq_wmma_prefill.inc"
#include "moe_core/hip_moe_rot_lut_f16_prefill.inc"
#include "hip_moe_prefill_route.inc"
#include "moe_core/hip_moe_prefill_g3.inc"
#include "moe_core/hip_moe_prefill_p1.inc"
#include "hip_moe_route_bf16.inc"
#include "moe_core/hip_moe_prefill_da16.inc"
#include "hip_moe_prefill_tile64.inc"
#include "hip_moe_prefill_tiers.inc"
#include "moe_core/hip_moe_prefill_p1da16.inc"
#include "hip_moe_prefill_small.inc"
// MoE tune bit 4: the FP16 images of the prompt rows (configured maximum rows x max_hidden halves, reserved at setup).
STRIX_MOE_PREFILL_SHARED_STATE(inline HipPrefillPool& f16_prefill_a16_pool(){static HipPrefillPool pool;return pool;})
uint4* f16_prefill_a16(bool setup = false) {
    auto& pool = f16_prefill_a16_pool();
    return static_cast<uint4*>(pool.get(static_cast<std::size_t>(prefill_pool_rows())*max_hidden*2U,
        "FP16 prefill A image allocation",setup));
}
// Bit 6 self-test: random FP16 scale pairs (every binade, signs, zeros, subnormals, non-finite) and codes; where the
// check admits the short path, its FP16 words must equal the base conversion's for every code. counts: tested, admitted,
// mismatches for K-quant (a = d*sc, b = -dmin*m) and Q5_1 (d*q + m); the last three count the rejected Q8_0 offset form
// (d*(q + 128) - 128*d), which differs from the base in the sign of zero, and are informational.
__device__ __forceinline__ unsigned long long selftest_mix(unsigned long long x) {
    x^=x>>33U;x*=0xff51afd7ed558ccdULL;x^=x>>33U;x*=0xc4ceb9fe1a85ec53ULL;x^=x>>33U;return x;
}
__device__ __forceinline__ unsigned selftest_f16(unsigned long long r) {
    const unsigned pick=static_cast<unsigned>(r&15U);
    if(pick==0U)return static_cast<unsigned>(r>>8U)&0x83ffU;          // zero / subnormal
    if(pick==1U)return 0x7c00U|(static_cast<unsigned>(r>>8U)&0x83ffU); // inf / nan
    if(pick<8U)return (static_cast<unsigned>(r>>8U)&0x8000U)|((3U+static_cast<unsigned>(r>>16U)%7U)<<10U)|(static_cast<unsigned>(r>>24U)&1023U);
    return static_cast<unsigned>(r>>8U)&0xffffU;                      // any bits
}
#if STRIX_KR_PART(6)  // launched by fast_dequant_selftest
__global__ void fast_dequant_selftest_kernel(unsigned long long seed,unsigned long long* counts) {
    const unsigned long long id=blockIdx.x*static_cast<unsigned long long>(blockDim.x)+threadIdx.x;
    unsigned long long r=selftest_mix(seed^(id*0x9e3779b97f4a7c15ULL));
    unsigned long long local[9]={};
    for(unsigned it=0;it<16U;++it) {
        r=selftest_mix(r+it);
        const unsigned hx=selftest_f16(r),hy=selftest_f16(selftest_mix(r^1U));
        const unsigned sc=static_cast<unsigned>(r>>40U)&63U,mn=static_cast<unsigned>(r>>46U)&63U;
        const bool q5=(r>>52U)&1U;
        const float d=__half2float(__ushort_as_half(static_cast<unsigned short>(hx))),dm=__half2float(__ushort_as_half(static_cast<unsigned short>(hy)));
        // K-quant sub-block.
        {
            const float a=d*static_cast<float>(sc),b=-(dm*static_cast<float>(mn));
            ++local[0];
            if(QwenKDecode::f16_affine_exact(hx,63U*(q5?31U:15U),hy,63U)) {
                ++local[1];
                for(unsigned q=0;q<(q5?32U:16U);q+=4U) {
                    const unsigned w=q|(q+1U)<<8U|(q+2U)<<16U|(q+3U)<<24U;
                    const uint2 x=QwenKScalarDecode::f16_affine_u8(w,a,b),y=QwenKDecode::f16_affine_u8_fast(w,a*16777216.0F,b);
                    local[2]+=(x.x!=y.x)+(x.y!=y.y);
                }
            }
        }
        // Q5_1 block.
        {
            ++local[3];
            if(QwenKDecode::f16_affine_exact(hx,31U,hy,1U)) {
                ++local[4];
                for(unsigned q=0;q<32U;q+=4U) {
                    const unsigned w=q|(q+1U)<<8U|(q+2U)<<16U|(q+3U)<<24U;
                    const uint2 x=QwenKScalarDecode::f16_affine_u8(w,d,dm),y=QwenKDecode::f16_affine_u8_fast(w,d*16777216.0F,dm);
                    local[5]+=(x.x!=y.x)+(x.y!=y.y);
                }
            }
        }
        // Q8_0: every signed byte.
        {
            ++local[6];
            if(((hx>>10U)&31U)!=31U) {
                ++local[7];
                for(unsigned q=0;q<256U;q+=4U) {
                    const unsigned w=q|(q+1U)<<8U|(q+2U)<<16U|(q+3U)<<24U;
                    const uint2 x=f16_scaled_s8(w,d),y=QwenKDecode::f16_affine_u8_fast(w^0x80808080U,d*16777216.0F,-128.0F*d);
                    local[8]+=(x.x!=y.x)+(x.y!=y.y);
                }
            }
        }
    }
    for(unsigned k=0;k<9U;++k)atomicAdd(counts+k,local[k]);
}
#endif
template<bool Q5K,bool Q51>
bool prefill_skew128_resources() {
    static const bool ok=[] {
        constexpr unsigned tune=kF16Skew128Tune;
        constexpr auto lds=strix::moe_core::GroupedF16Skew128::lds_bytes;
        const bool gate=strix::core::hip_tile_resources<project_quantized_prefill_f16x<Q5K,tune>>("moe-skew128-gate-up",lds);
        const bool down=strix::core::hip_tile_resources<down_prefill_f16x<Q51,tune>>("moe-skew128-down",lds);
        return gate&&down;
    }();
    return ok;
}
bool overlap(DeviceBytes a,DeviceBytes b){return a.address<b.address+b.bytes&&b.address<a.address+a.bytes;}
template<bool Q51,unsigned Tune> void prefill_route_i8_resources() {
    static const bool admitted=[]{
        constexpr unsigned Threads=F16Tile<Tune>::Threads;
        const auto base=STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16_certificate_bf16,Q51,Tune);
        const auto compact=STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16_certificate_i8,Q51,Tune);
        hipFuncAttributes a{},b{};int old_blocks=0,new_blocks=0;
        hip_check(hipFuncGetAttributes(&a,reinterpret_cast<const void*>(base)),"route BF16 resource attributes");
        hip_check(hipFuncGetAttributes(&b,reinterpret_cast<const void*>(compact)),"route I8 resource attributes");
        hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&old_blocks,base,Threads,0),"route BF16 occupancy");
        hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&new_blocks,compact,Threads,0),"route I8 occupancy");
        const bool ok=old_blocks>0&&new_blocks>=old_blocks&&b.localSizeBytes<=a.localSizeBytes;
        std::fprintf(stderr,"moe-route-i8-resource tune=%u q51=%u vgpr=%d->%d lds=%zu->%zu local=%zu->%zu blocks=%d->%d %s\n",
            Tune,static_cast<unsigned>(Q51),a.numRegs,b.numRegs,a.sharedSizeBytes,b.sharedSizeBytes,a.localSizeBytes,b.localSizeBytes,
            old_blocks,new_blocks,ok?"ADMIT":"BEST-ALREADY");
        return ok;
    }();
    if(!admitted)throw std::runtime_error("BEST-ALREADY: MoE route I8 drops occupancy or increases private storage; restore route BF16");
}
void prefill_resources_at(const void* kernel,const char* name,unsigned tune,unsigned threads) {
    static const bool enabled=strix::envcfg::flag("STRIX_INTPREFILL_RESOURCES", false);
    if(!enabled)return;
    hipFuncAttributes attributes{};int blocks=0;
    hip_check(hipFuncGetAttributes(&attributes,kernel),"prefill resource attributes");
    hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,static_cast<int>(threads),0),"prefill resident block query");
    std::fprintf(stderr,"intprefill-resource %s tune=%u threads=%u vgpr=%d lds=%zu local=%zu resident_blocks_per_mp=%d\n",
        name,tune,threads,attributes.numRegs,attributes.sharedSizeBytes,attributes.localSizeBytes,blocks);
}
template<auto Kernel,unsigned Threads> void prefill_resources(const char* name,unsigned tune) {
    prefill_resources_at(reinterpret_cast<const void*>(Kernel),name,tune,Threads);
}
// FP16 h on the qpf2k/moe-mi DA16 gate/up (STRIX_QPF2K_MOE_H_FP16, strix/moe_q51_prompt_plan.hpp): the H16 header-reuse
// entry against the FP32 header-reuse entry, once per (Q5K, Tune). The H16 body keeps its h values live across the
// max |h| barriers; this admits it only without residency loss, private memory or more than 192 VGPRs (two 16-wave
// CTAs per WGP at tune 82). The line is printed whenever the lever is requested (the device witness of the budget).
template<bool Q5K,unsigned Tune> bool prefill_h16_mi_resources() {
    static const bool admitted=[]{
        constexpr unsigned Threads=F16Tile<Tune>::Threads;
        const auto base=project_quantized_prefill_f16x_da16_mg<Q5K,Tune>;
        const auto h16=project_quantized_prefill_f16x_da16_mg<Q5K,Tune,F16TileX<Tune,0U>,true>;
        hipFuncAttributes a{},b{};int before=0,after=0;
        hip_check(hipFuncGetAttributes(&a,reinterpret_cast<const void*>(base)),"MoE FP16 h base attributes");
        hip_check(hipFuncGetAttributes(&b,reinterpret_cast<const void*>(h16)),"MoE FP16 h attributes");
        hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&before,base,static_cast<int>(Threads),0),"MoE FP16 h base occupancy");
        hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&after,h16,static_cast<int>(Threads),0),"MoE FP16 h occupancy");
        const bool ok=::strix::moe_q4k_a8::q51_prompt::resources_admitted(b.numRegs,
            static_cast<unsigned long long>(b.localSizeBytes),before,after);
        std::fprintf(stderr,"intprefill-resource %s tune=%u threads=%u vgpr=%d lds=%zu local=%zu resident_blocks_per_mp=%d "
            "(FP32 h: vgpr=%d lds=%zu local=%zu resident_blocks_per_mp=%d) %s\n",Q5K?"gate_up_q5k_da16_h16":"gate_up_q4k_da16_h16",
            Tune,Threads,b.numRegs,b.sharedSizeBytes,b.localSizeBytes,after,a.numRegs,a.sharedSizeBytes,a.localSizeBytes,before,
            ok?"ADMIT":"SKIP");
        return ok;
    }();
    return admitted;
}
// Bound resource growth before publishing engagement. Query only for requested
// prepared consumers; OFF never performs an additional runtime resource query.
template<unsigned Tune,bool DA16> bool direct_b_resource_admitted() {
    static const bool admitted=[]{
        hipFuncAttributes a{};
        hip_check(hipFuncGetAttributes(&a,reinterpret_cast<const void*>(direct_b_kernel<Tune,DA16>())),"direct B resources");
        // Split gate/up waves keep tune 82's eight row16 accumulators within
        // the same register ceiling as the four paired row16 tiles at 80/88.
        constexpr int ceiling=160;
        return a.numRegs<=ceiling && a.sharedSizeBytes<=20000U && a.localSizeBytes==0U;
    }();
    return admitted;
}
void range(DeviceBytes v){if(!v.address||!v.bytes||v.bytes>UINTPTR_MAX-v.address)throw std::invalid_argument("A8 CSR gate/up owner range is invalid");}
struct Prepared {
    HostRows rows;DeviceCsr csr;
    // The by-value table of a union of up to max_union_rows rows.
    DeviceRows narrow(unsigned count) const {
        if(count>max_union_rows)throw std::logic_error("A8 CSR row table exceeds the by-value rows");
        DeviceRows out;
        for(unsigned r=0;r<count;++r) {
            out.codes[r]=rows.codes[r];out.deltas[r]=rows.deltas[r];out.sums[r]=rows.sums[r];out.routes[r]=rows.routes[r];
            out.status[r]=rows.status[r];out.output[r]=rows.output[r];out.down_codes[r]=rows.down_codes[r];
            out.down_deltas[r]=rows.down_deltas[r];out.down_sums[r]=rows.down_sums[r];out.rawdots[r]=rows.rawdots[r];
        }
        return out;
    }
};
Prepared prepare(const Request& request,std::span<const Bindings> rows,const q51_known_rows::Workspace& workspace,hipStream_t stream) {
    if(resolved_gate_operand(request)!=operand_from_ggml_type(request.gate_type)||
       resolved_up_operand(request)!=operand_from_ggml_type(request.up_type))
        throw std::invalid_argument("A8 known-window forms take gate_type/up_type only");
    if(rows.size()!=2U&&!moe_core::decode_cohort_union_rows(rows.size(),max_cohort_union_rows))
        throw std::invalid_argument("A8 CSR gate/up requires R2/R4/R8 or a cohort union of 4..128 rows");
    // validate() admits the C1 envelope (I <= 1536, K <= 16); the multi-row forms keep the Qwen bounds: LDS [Rows][max_rows]
    // and the ten-slot device plan. Exact unions use a separate launch contract.
    if(request.shape.rows>max_rows||request.shape.top_k>max_top_k)
        throw std::invalid_argument("A8 multi-row forms admit I <= 640 and K <= 10 only");
    // The bound of the all-rows staging form (project_csr); cohort unions run the window kernels only.
    if(rows.size()<=8U&&staged_activation_bytes(static_cast<unsigned>(rows.size()))>65536U)
        throw std::invalid_argument("A8 CSR gate/up staging exceeds bounded LDS budget");
    const auto layout=q51_known_rows::scratch_layout(static_cast<unsigned>(rows.size()),request.shape.experts,request.shape.top_k);
    const DeviceBytes csr{workspace.memory.arena_base,workspace.memory.arena_bytes};range(csr);
    if(!workspace.owner||!workspace.memory.execution_identity||!workspace.memory.allocation_generation||
        csr.address%256U||csr.bytes!=layout.bytes)throw std::invalid_argument("A8 CSR gate/up retained CSR owner differs");
    if(!stream||stream==hipStreamLegacy||stream==hipStreamPerThread)throw std::invalid_argument("A8 CSR gate/up admits explicit eager streams only");
    hipStreamCaptureStatus capture=hipStreamCaptureStatusNone;hip_check(hipStreamIsCapturing(stream,&capture),"A8 CSR gate/up capture query");
    // Only the narrow table is passed by value. A wide union borrows a
    // pinned staging slot that the graph cannot retain.
    if (capture != hipStreamCaptureStatusNone && (rows.size() > 8U ||
        capture != hipStreamCaptureStatusActive || !dist::lockstep::WindowRecording::owns(stream)))
        throw std::invalid_argument("A8 CSR gate/up admits explicit eager streams only");
    Prepared out;std::array<DeviceBytes,5U*max_cohort_union_rows> writes{};std::array<DeviceBytes,4U*max_cohort_union_rows> reads{};
    for(unsigned r=0;r<rows.size();++r) {
        const auto& b=rows[r];validate(request,b);
        if(b.gate.address!=rows.front().gate.address||b.gate.bytes!=rows.front().gate.bytes||
           b.up.address!=rows.front().up.address||b.up.bytes!=rows.front().up.bytes)
            throw std::invalid_argument("A8 CSR gate/up weight owners differ");
        const std::array mutable_views{b.codes,b.deltas,b.sums,b.status,b.output};
        const std::array readonly_views{b.input,b.gate,b.up,b.routes};
        for(unsigned v=0;v<5U;++v)writes[5U*r+v]=mutable_views[v];
        for(unsigned v=0;v<4U;++v)reads[4U*r+v]=readonly_views[v];
        out.rows.codes[r]=reinterpret_cast<const signed char*>(b.codes.address);out.rows.deltas[r]=reinterpret_cast<const float*>(b.deltas.address);
        out.rows.sums[r]=reinterpret_cast<const int*>(b.sums.address);out.rows.routes[r]=reinterpret_cast<const unsigned*>(b.routes.address);
        out.rows.status[r]=reinterpret_cast<unsigned*>(b.status.address);out.rows.output[r]=reinterpret_cast<float*>(b.output.address);
    }
    // Sorted sweeps (a 128-row union has 640 mutable and 512 read-only views).
    const std::span<const DeviceBytes> mutable_rows(writes.data(),5U*rows.size()),readonly_rows(reads.data(),4U*rows.size());
    for(const auto w:mutable_rows){range(w);if(overlap(csr,w))throw std::invalid_argument("A8 CSR gate/up CSR aliases row storage");}
    for(const auto r:readonly_rows)range(r);
    if(ranges_alias(mutable_rows))throw std::invalid_argument("A8 CSR gate/up mutable row owners alias");
    if(ranges_overlap(mutable_rows,readonly_rows))throw std::invalid_argument("A8 CSR gate/up writable/read-only owners alias");
    for(const auto r:readonly_rows)if(overlap(csr,r))throw std::invalid_argument("A8 CSR gate/up CSR aliases read-only owner");
    const auto ptr=[&](std::uint64_t offset){return reinterpret_cast<unsigned*>(csr.address+offset);};
    out.csr={ptr(layout.header),ptr(layout.offsets),ptr(layout.touched),ptr(layout.rows),ptr(layout.slots),ptr(layout.batch_experts),ptr(layout.batch_begins)};
    return out;
}
} // namespace
#if STRIX_KR_PART(0)
bool ranges_overlap(std::span<const DeviceBytes> a,std::span<const DeviceBytes> b) {
    if(a.empty()||b.empty())return false;
    // Merge by start address: an interval overlaps the other set iff it starts before the furthest end seen there.
    std::vector<std::pair<DeviceBytes,bool>> all;all.reserve(a.size()+b.size());
    for(const auto x:a)all.push_back({x,false});
    for(const auto x:b)all.push_back({x,true});
    std::sort(all.begin(),all.end(),[](const auto& l,const auto& r){return l.first.address<r.first.address;});
    std::uintptr_t end[2]={0,0};
    for(const auto& [x,side]:all) {
        if(x.address<end[!side])return true;
        end[side]=std::max<std::uintptr_t>(end[side],x.address+x.bytes);
    }
    return false;
}
bool ranges_alias(std::span<const DeviceBytes> a) {
    std::vector<DeviceBytes> sorted(a.begin(),a.end());
    std::sort(sorted.begin(),sorted.end(),[](DeviceBytes l,DeviceBytes r){return l.address<r.address;});
    std::uintptr_t end=0;
    for(const auto x:sorted){if(x.address<end)return true;end=std::max<std::uintptr_t>(end,x.address+x.bytes);}
    return false;
}
void upload_row_table(std::uintptr_t device,const void* host,std::size_t bytes,hipStream_t stream) {
    // Pinned staging ring: a slot is rewritten only after its previous copy completed (its event), so the host
    // may run ahead by up to kSlots uploads.
    constexpr unsigned kSlots=256U;
    constexpr std::size_t kSlotBytes=q51_known_rows::row_table_bytes(max_cohort_union_rows);
    struct Slot{void* host=nullptr;hipEvent_t done=nullptr;};
    static std::mutex mutex;static std::array<Slot,kSlots> slots;static unsigned next=0U;
    if(!device||!host||!bytes||bytes>kSlotBytes||!stream)throw std::invalid_argument("A8 window row table upload is invalid");
    const std::lock_guard lock(mutex);
    auto& slot=slots[next];next=(next+1U)%kSlots;
    if(!slot.host) {
        hip_check(hipHostMalloc(&slot.host,kSlotBytes,hipHostMallocDefault),"A8 window row table staging");
        hip_check(hipEventCreateWithFlags(&slot.done,hipEventDisableTiming),"A8 window row table event");
    } else hip_check(hipEventSynchronize(slot.done),"A8 window row table staging reuse");
    std::memcpy(slot.host,host,bytes);
    hip_check(hipMemcpyAsync(reinterpret_cast<void*>(device),slot.host,bytes,hipMemcpyHostToDevice,stream),"A8 window row table upload");
    hip_check(hipEventRecord(slot.done,stream),"A8 window row table staging event");
}
void enqueue_window(const Request& request,std::span<const Bindings> rows,const q51_known_rows::Workspace& workspace,
    const WindowRows& window,hipStream_t stream,unsigned active) {
    auto p=prepare(request,rows,workspace,stream);
    const DeviceBytes csr{workspace.memory.arena_base,workspace.memory.arena_bytes};
    const bool a8=window.down_type!=0U,q5k=request.gate_type==13U,q20=request.gate_type==42U,
        iq=gsq_a8::gate_type(request.gate_type)&&!q20;
    if((a8&&window.down_type!=7U&&window.down_type!=8U&&!gsq_a8::down_type(window.down_type))||((q5k||q20||iq)&&!a8))
        throw std::invalid_argument("A8 window down/gate format combination is invalid");
    const auto count=static_cast<unsigned>(rows.size()),groups=request.shape.rows/32U;
    const auto live_rows=active?active:count;
    const bool wide=count>max_union_rows;
    // Views of every row (the cleared regions and the down views must not alias any of them).
    std::vector<DeviceBytes> clears,row_views,down_views,down_disjoint;
    clears.reserve(count);row_views.reserve(8U*count);
    for(unsigned q=0;q<count;++q)for(const auto view:{rows[q].codes,rows[q].deltas,rows[q].sums,rows[q].status,
        rows[q].output,rows[q].input,rows[q].routes,window.route_weights[q]})row_views.push_back(view);
    std::array<const void*,max_cohort_union_rows> input{};std::array<const float*,max_cohort_union_rows> route_weights{};
    std::array<float*,max_cohort_union_rows> clear_rows{};
    for(unsigned r=0;r<count;++r) {
        const auto& b=rows[r];const auto weights=window.route_weights[r],clear=window.clear[r];
        range(weights);range(clear);
        if(weights.bytes<4ULL*request.shape.top_k||clear.bytes!=window.clear[0].bytes||clear.bytes%4U||clear.address%4U||
           clear.bytes/4U>UINT32_MAX||overlap(clear,csr)||overlap(weights,csr))
            throw std::invalid_argument("A8 window row extent is invalid");
        clears.push_back(clear);
        if(a8) {
            const std::array down{window.down_codes[r],window.down_deltas[r],window.down_sums[r],window.rawdots[r]};
            const std::array<std::uint64_t,4> need{static_cast<std::uint64_t>(request.shape.top_k)*request.shape.rows,
                4ULL*request.shape.top_k*groups,4ULL*request.shape.top_k*groups,4ULL*request.shape.top_k*request.shape.hidden};
            for(unsigned i=0;i<4U;++i) {
                range(down[i]);
                if(down[i].bytes<need[i]||down[i].address%16U||overlap(down[i],csr)||overlap(down[i],window.down_weights))
                    throw std::invalid_argument("A8 window down row view is invalid");
                down_views.push_back(down[i]);
            }
            p.rows.down_codes[r]=reinterpret_cast<signed char*>(window.down_codes[r].address);
            p.rows.down_deltas[r]=reinterpret_cast<float*>(window.down_deltas[r].address);
            p.rows.down_sums[r]=reinterpret_cast<int*>(window.down_sums[r].address);
            p.rows.rawdots[r]=reinterpret_cast<float*>(window.rawdots[r].address);
        }
        input[r]=reinterpret_cast<const void*>(b.input.address);
        route_weights[r]=reinterpret_cast<const float*>(weights.address);clear_rows[r]=reinterpret_cast<float*>(clear.address);
    }
    if(ranges_overlap(clears,row_views))throw std::invalid_argument("A8 window cleared region aliases row storage");
    if(a8) {
        down_disjoint=row_views;
        for(unsigned q=0;q<count;++q)for(const auto view:{rows[q].gate,rows[q].up,window.clear[q]})down_disjoint.push_back(view);
        if(ranges_overlap(down_views,down_disjoint))throw std::invalid_argument("A8 window down row view aliases row storage");
        if(ranges_alias(down_views))throw std::invalid_argument("A8 window down row views alias");
        range(window.down_weights);
        if(window.down_weights.bytes!=static_cast<std::uint64_t>(request.shape.experts)*request.shape.hidden*
               down_row_bytes(window.down_type,request.shape.rows)||
           request.shape.rows>max_rows||request.shape.rows%128U||request.shape.hidden%64U||overlap(window.down_weights,csr))
            throw std::invalid_argument("A8 window down weights/geometry are invalid");
    }
    const CsrRows csr_rows{p.csr.summary,p.csr.offsets,p.csr.touched,p.csr.rows,p.csr.slots,p.csr.experts,p.csr.begins};
    const bool step16 = count==16U && cohort_step_rows()==16U;
    const auto active_rows = active ? active : count;
    const bool wmma = wmma_window_enabled() && (a8 || !wide) && wmma_window_supported(request.shape.hidden, request.shape.rows,
        active_rows, request.gate_type, request.up_type, window.down_type);
    if(window.local_batches && (wide || wmma || a8 || window.single_read))
        throw std::invalid_argument("local window batches require the narrow float down union");
    if(window.single_read && (!moe::routed_window_single_read_supported(count,!a8,wmma) ||
        request.gate_type!=12U || request.up_type!=12U))
        throw std::invalid_argument("single-read window requires narrow Q4_K gate/up and float down");
    if(window.singleton_direct && !window.single_read)
        throw std::invalid_argument("the singleton form requires the single-read window");
    if(wmma) hip::arch::require_current_device(hip::arch::LaunchRequirement::Rdna3Layout);
    static const unsigned r16_project_g=[] {
        const char* value=::strix::levers::raw("STRIX_MOE_R16_PROJECT_G");
        if(!value)return strix::cohort_auto()?4U:16U;
        if(value[0]=='1' && value[1]=='6' && value[2]=='\0')return 16U;
        if((value[0]=='8' && value[1]=='\0'))return 8U;
        if((value[0]=='4' && value[1]=='\0'))return 4U;
        throw std::invalid_argument("STRIX_MOE_R16_PROJECT_G must be 4, 8 or 16");
    }();
    const auto clear_words=static_cast<unsigned>(window.clear[0].bytes/4U);
    DeviceRowsTable table{};
    if(!wide) {
        PrologueRows v;
        for(unsigned r=0;r<count;++r) {
            v.input[r]=input[r];v.routes[r]=p.rows.routes[r];v.route_weights[r]=route_weights[r];
            v.codes[r]=const_cast<signed char*>(p.rows.codes[r]);v.deltas[r]=const_cast<float*>(p.rows.deltas[r]);
            v.sums[r]=const_cast<int*>(p.rows.sums[r]);v.status[r]=p.rows.status[r];v.clear[r]=clear_rows[r];
        }
        v.csr=csr_rows;
        // Float Q5_1 down stages a bounded number of assignments per CTA.
        // Repeated expert slots can outnumber live rows in an uncapped batch.
        const auto batch_cap=step16?16U:8U;
        enqueue_prologue(request,v,count,clear_words,stream,active,wmma?wmma_batch:a8?batch_cap:std::min(batch_cap,live_rows),
            window.single_read);
        if(window.local_batches) {
            const auto part=window.local_batches(csr_rows);
            if(!part.summary || !part.rows || !part.slots || !part.experts || !part.begins)
                throw std::invalid_argument("missing local window batch views");
            p.csr={part.summary,part.offsets,part.touched,part.rows,part.slots,part.experts,part.begins};
        }
    } else {
        // Wide cohort union: every row column into the workspace table region (q51_known_rows::ScratchLayout::tables),
        // then the narrow launches' kernels over the device columns.
        const auto layout=q51_known_rows::scratch_layout(count,request.shape.experts,request.shape.top_k);
        if(!layout.tables)throw std::logic_error("A8 wide cohort union has no row table region");
        std::vector<std::uint64_t> host(static_cast<std::size_t>(column_rawdots+1U)*count);
        const auto put=[&](unsigned column,unsigned r,const void* pointer){host[static_cast<std::size_t>(column)*count+r]=reinterpret_cast<std::uintptr_t>(pointer);};
        for(unsigned r=0;r<count;++r) {
            put(column_input,r,input[r]);put(column_routes,r,p.rows.routes[r]);put(column_route_weights,r,route_weights[r]);
            put(column_codes,r,p.rows.codes[r]);put(column_deltas,r,p.rows.deltas[r]);put(column_sums,r,p.rows.sums[r]);
            put(column_status,r,p.rows.status[r]);put(column_clear,r,clear_rows[r]);put(column_output,r,p.rows.output[r]);
            put(column_down_codes,r,p.rows.down_codes[r]);put(column_down_deltas,r,p.rows.down_deltas[r]);
            put(column_down_sums,r,p.rows.down_sums[r]);put(column_rawdots,r,p.rows.rawdots[r]);
        }
        const auto base=workspace.memory.arena_base+layout.tables;
        upload_row_table(base,host.data(),host.size()*sizeof(std::uint64_t),stream);
        const auto column=[&]<class T>(unsigned c){return reinterpret_cast<T* const*>(base+static_cast<std::uint64_t>(c)*count*sizeof(std::uint64_t));};
        PrologueRowsTable v;
        v.input=column.template operator()<const void>(column_input);v.routes=column.template operator()<const unsigned>(column_routes);
        v.route_weights=column.template operator()<const float>(column_route_weights);v.codes=column.template operator()<signed char>(column_codes);
        v.deltas=column.template operator()<float>(column_deltas);v.sums=column.template operator()<int>(column_sums);
        v.status=column.template operator()<unsigned>(column_status);v.clear=column.template operator()<float>(column_clear);
        v.csr=csr_rows;
        table={column.template operator()<const signed char>(column_codes),column.template operator()<const float>(column_deltas),
            column.template operator()<const int>(column_sums),column.template operator()<const unsigned>(column_routes),
            column.template operator()<unsigned>(column_status),column.template operator()<float>(column_output),
            column.template operator()<signed char>(column_down_codes),column.template operator()<float>(column_down_deltas),
            column.template operator()<int>(column_down_sums),column.template operator()<float>(column_rawdots)};
        enqueue_prologue(request,v,count,clear_words,stream,active,wmma?wmma_batch:8U);
    }
    const auto* gate=reinterpret_cast<const unsigned char*>(rows.front().gate.address);
    const auto* up=reinterpret_cast<const unsigned char*>(rows.front().up.address);
    const dim3 project_grid(request.shape.rows/32U,live_rows*request.shape.top_k);
    // STRIX_MOE_GATEUP_CHUNK=5: half the Q4_K blocks in registers at a time (same sums).
    static const bool half_chunk=[]{const char* v=::strix::levers::raw("STRIX_MOE_GATEUP_CHUNK");return v && v[0]=='5';}();
    const auto launch=[&]<class View>(const View& view) {
        if(wmma) {
            using WmmaView=WmmaWindowView<View>;
            const WmmaView rows_view{view,csr_rows,count,a8};
            const unsigned assignments=active_rows*request.shape.top_k;
            const unsigned batches=std::min(assignments,request.shape.experts+(assignments+wmma_batch-1U)/wmma_batch);
            constexpr unsigned waves=16U;
            static_assert(wmma_window_intermediate_tile==8U*waves && wmma_window_hidden_tile==16U*waves);
            const dim3 project_tiles(batches,request.shape.rows/wmma_window_intermediate_tile);
            if(q5k) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_wmma<true,waves,false,false,WmmaView>),
                project_tiles,dim3(32U*waves),0,stream,gate,up,rows_view,request.shape.hidden,request.shape.rows,0.0F);
            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_wmma<false,waves,false,false,WmmaView>),
                project_tiles,dim3(32U*waves),0,stream,gate,up,rows_view,request.shape.hidden,request.shape.rows,0.0F);
            hip_check(hipGetLastError(),"A8 window WMMA gate/up");
            if(!a8) return;

            const auto* down=reinterpret_cast<const unsigned char*>(window.down_weights.address);
            const dim3 down_tiles(batches,request.shape.hidden/wmma_window_hidden_tile);
            const auto project_down=[&]<unsigned Width>() {
                if(window.down_type==7U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_wmma<true,waves,false,false,false,WmmaView,Width>),
                    down_tiles,dim3(32U*waves),0,stream,down,rows_view,request.shape.hidden,request.shape.rows);
                else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_wmma<false,waves,false,false,false,WmmaView,Width>),
                    down_tiles,dim3(32U*waves),0,stream,down,rows_view,request.shape.hidden,request.shape.rows);
            };
            if(request.shape.rows==max_rows) project_down.template operator()<max_rows>();
            else project_down.template operator()<512U>();
            hip_check(hipGetLastError(),"A8 window WMMA down");
            return;
        }
        constexpr bool table_rows=std::is_same_v<View,DeviceRowsTable>;
        if constexpr(!table_rows) {
            if(window.single_read) {
                // The 16-row step's G16 / G8 gate/up forms take precedence over the singleton gate/up form (same bits;
                // the down kernel keeps the singleton form). Say once which gate/up form ran, so a receipt of the
                // singleton arm names the effective form (strix-decline/v1), and once when the singleton form ran.
                if(window.singleton_direct && step16 && r16_project_g!=4U) {
                    static std::atomic<bool> noted{false};
                    if(!noted.exchange(true))
                        ::strix::profile::record_decline({"STRIX_MOE_WINDOW_SINGLETON","1",
                            std::string("gate/up project_window G")+std::to_string(r16_project_g)+" (down: singleton)",
                            ::strix::profile::DeclineOrigin::backend,"",
                            "STRIX_MOE_R16_PROJECT_G selects the 16-row step's gate/up form"},std::cerr);
                } else if(window.singleton_direct) {
                    static std::atomic<bool> witnessed{false};
                    if(!witnessed.exchange(true))
                        std::fprintf(stderr,"moe-window-singleton active gate/up=singleton down=singleton rows=%u\n",count);
                }
                if(step16 && r16_project_g==16U) {
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_window<16U,false,false,max_hidden/256U,View,true>),
                        project_grid,dim3(256),0,stream,gate,up,view,p.csr,count,request.shape.hidden,request.shape.rows);
                } else if(step16 && r16_project_g==8U) {
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_window_split<8U,false,false,true>),
                        project_grid,dim3(256),0,stream,gate,up,view,p.csr,count,request.shape.hidden,request.shape.rows);
                } else if(window.singleton_direct) {
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_window_split<4U,false,false,true,true>),
                        project_grid,dim3(256),0,stream,gate,up,view,p.csr,count,request.shape.hidden,request.shape.rows);
                } else {
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_window_split<4U,false,false,true>),
                        project_grid,dim3(256),0,stream,gate,up,view,p.csr,count,request.shape.hidden,request.shape.rows);
                }
                hip_check(hipGetLastError(),"A8 window single-read gate/up");
                return;
            }
        }
        // Keep the full-owner group sizes. Padded float R4/R8 with at most
        // two live rows can reuse the R2 form after the prologue caps batches.
        const auto by_width=[&](auto&& body) {
            if constexpr(table_rows) body.template operator()<4U>();
            else if(step16) body.template operator()<16U>();
            else if(count==2U || (!a8 && count<=8U && live_rows<=2U)) body.template operator()<2U>();
            else body.template operator()<4U>();
        };
        // Down batches: 16 at R16, whole R2 / R4, otherwise the 8-assignment CSR batch (wide cohort unions too).
        const auto by_batch=[&](auto&& body) {
            if constexpr(table_rows) body.template operator()<8U>();
            else if(step16) body.template operator()<16U>();
            else if(count==2U) body.template operator()<2U>();
            else if(count==4U) body.template operator()<4U>();
            else body.template operator()<8U>();
        };
        const auto project=[&]<bool Q5,bool A8,unsigned Chunk>() {
            by_width([&]<unsigned G>() {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_window<G,Q5,A8,Chunk,View>),project_grid,dim3(256),0,stream,
                    gate,up,view,p.csr,count,request.shape.hidden,request.shape.rows);
            });
        };
        const auto iq_project=[&]<std::uint32_t T>() {
            by_width([&]<unsigned G>() {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_window_iq<T,G,View>),project_grid,dim3(256),0,stream,
                    gate,up,view,p.csr,count,request.shape.hidden,request.shape.rows);
            });
        };
        constexpr unsigned full_chunk=max_hidden/256U;
        bool split=false;
        if constexpr(!table_rows) split=step16 && r16_project_g!=16U;
        if(request.gate_type==gsq_a8::type_iq2_s)iq_project.template operator()<gsq_a8::type_iq2_s>();
        else if(request.gate_type==gsq_a8::type_iq3_xxs)iq_project.template operator()<gsq_a8::type_iq3_xxs>();
        else if(request.gate_type==gsq_a8::type_iq3_s)iq_project.template operator()<gsq_a8::type_iq3_s>();
        else if(request.gate_type==gsq_a8::type_iq4_xs)iq_project.template operator()<gsq_a8::type_iq4_xs>();
        else if(q20)by_width([&]<unsigned G>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_window_q20<G,View>),project_grid,dim3(256),0,stream,
                gate,up,view,p.csr,count,request.shape.hidden,request.shape.rows);
        });
        else if(split) {
            if constexpr(!table_rows) {
                const auto split_project=[&]<unsigned G,bool Q5,bool A8>() {
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_window_split<G,Q5,A8>),project_grid,dim3(256),0,stream,
                        gate,up,view,p.csr,count,request.shape.hidden,request.shape.rows);
                };
                const auto split_width=[&]<unsigned G>() {
                    if(!a8)split_project.template operator()<G,false,false>();
                    else if(q5k)split_project.template operator()<G,true,true>();
                    else split_project.template operator()<G,false,true>();
                };
                if(r16_project_g==8U)split_width.template operator()<8U>();
                else split_width.template operator()<4U>();
            }
        }
        else if(!a8 && half_chunk)project.template operator()<false,false,5U>();
        else if(!a8)project.template operator()<false,false,full_chunk>();
        else if(!q5k && half_chunk)project.template operator()<false,true,5U>();
        else if(!q5k)project.template operator()<false,true,full_chunk>();
        else project.template operator()<true,true,full_chunk>();
        hip_check(hipGetLastError(),"A8 window shared gate/up projection");
        if(!a8)return;
        const auto* down=reinterpret_cast<const unsigned char*>(window.down_weights.address);
        const dim3 down_grid(request.shape.hidden/64U,count*request.shape.top_k);
        // Opt-in R16 stages a whole expert batch; all other unions retain the R8 batch cap.
        if(window.down_type==gsq_a8::type_iq4_nl)by_batch([&]<unsigned R>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_window_iq<gsq_a8::type_iq4_nl,R,View>),down_grid,dim3(256),0,
                stream,down,view,p.csr,count,request.shape.hidden,request.shape.rows);
        });
        else if(window.down_type==42U)by_batch([&]<unsigned R>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_window_q20<R,View>),down_grid,dim3(256),0,stream,
                down,view,p.csr,count,request.shape.hidden,request.shape.rows);
        });
        else if(window.down_type==7U)by_batch([&]<unsigned R>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_window<R,true,View>),down_grid,dim3(256),0,stream,down,view,p.csr,
                count,request.shape.hidden,request.shape.rows);
        });
        else by_batch([&]<unsigned R>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_window<R,false,View>),down_grid,dim3(256),0,stream,down,view,p.csr,
                count,request.shape.hidden,request.shape.rows);
        });
        hip_check(hipGetLastError(),"A8 window shared integer down");
    };
    if(wide)launch(table);else launch(p.narrow(count));
}
PrefillKernelForm prefill_kernel_form(const Request& request,unsigned down_type,int form) {
    const auto& shape=request.shape;
    if(form==kquant_gate_a8_form&&kquant_gate_a8_supported(shape.hidden,shape.rows,shape.experts,shape.top_k,
        shape.logical_rows,request.gate_type,request.up_type,down_type))
        return kquant_down_uses_a8(down_type) ? PrefillKernelForm::iu8_wmma : PrefillKernelForm::iu8_gate_f16_down;
    const bool q20=gsq_a8::gate_type(request.gate_type);
    // STRIX_PREFILL_MOE_WMMA=0/1: dot4 or iu8 WMMA kernels (bit-identical results; default WMMA).
    static const int wmma_env=strix::envcfg::integer("STRIX_PREFILL_MOE_WMMA", -1);
    // GSQ experts take the FP16 forms (hip_moe_gsq_f16_prefill.inc: every GSQ gate/up type with a GSQ down type, Q2_0 or
    // IQ4_NL) unless STRIX_GSQ_PREFILL_F16=0 (gsq_prefill_f16_enabled).
    static const bool gsq_f16_env=gsq_prefill_f16_enabled();
    // The GSQ decoders read rows as whole dwords and 18-byte blocks in even/odd pairs (hip_moe_gsq_weights.inc): rows of
    // another geometry keep the A8 forms.
    const bool gsq_f16=::strix::weight::hip::gsq_f16_prefill_capable(request.gate_type,down_type,request.shape.hidden,
        request.shape.rows);
    // GSQ Q2_0 gate/up with Q2_0 down also has the iu8 WMMA form (hip_moe_gsq_wmma_prefill.inc, bit-identical to dot4).
    const bool gsq_q20=q20&&request.gate_type==gsq_a8::type_q2_0&&down_type==gsq_a8::type_q2_0;
    const bool fast_form=form>=3&&form<=66;
    if(fast_form&&(!q20||(gsq_f16&&gsq_f16_env)))return PrefillKernelForm::f16_wmma;
    // A GSQ expert the fast profile leaves on the A8 forms selects iu8 or dot4 as the A8 profile does (form -1:
    // STRIX_PREFILL_MOE_WMMA, iu8 by default, dot4 with =0).
    const int a8_form=fast_form?-1:form;
    // Whole CTA tiles; the WMMA down is unrolled for width = max_rows.
    const bool wmma_shape=request.shape.rows==max_rows&&request.shape.hidden%256U==0U;
    return (!q20||gsq_q20)&&wmma_shape&&(a8_form>=0?a8_form>=1:wmma_env>=0?wmma_env==1:true)?PrefillKernelForm::iu8_wmma:
        PrefillKernelForm::dot4;
}
PrefillKernelForm prefill_kernel_form(const Request& request,WeightOperand down_operand,int form) {
    if(resolved_gate_operand(request)==WeightOperand::int4_g128||down_operand==WeightOperand::int4_g128)
        return form==0?PrefillKernelForm::dot4:PrefillKernelForm::iu8_wmma;
    return prefill_kernel_form(request,ggml_type_of(down_operand),form);
}
#endif
inline unsigned& prefill_last_tune_value(){static thread_local unsigned v=0U;return v;}
// STRIX_QPF2K_SCHED bit 64: the armed one-shot stage hook of this thread (see set_prefill_stage_hook).
struct PrefillStageHookSlot { PrefillStageHook hook=nullptr; void* user=nullptr; unsigned stage=0U; };
inline PrefillStageHookSlot& prefill_stage_hook_slot(){static thread_local PrefillStageHookSlot v;return v;}
#if STRIX_KR_PART(0)
void set_prefill_stage_hook(PrefillStageHook hook,void* user,unsigned stage) {
    auto& slot=prefill_stage_hook_slot();
    if(hook&&(slot.hook||stage<1U||stage>3U))throw std::logic_error("known prefill stage hook armed twice or at an unknown stage");
    slot=hook?PrefillStageHookSlot{hook,user,stage}:PrefillStageHookSlot{};
}
// Runs the armed hook once when `stage` reaches its stage (3 runs it for every earlier stage the call did not reach).
void prefill_stage_reached(unsigned stage,hipStream_t stream) {
    auto& slot=prefill_stage_hook_slot();
    if(!slot.hook||stage<slot.stage)return;
    const auto armed=slot;slot={};
    armed.hook(armed.user,stream);
}
bool prefill_stage_hook_armed(){return prefill_stage_hook_slot().hook!=nullptr;}
unsigned prefill_effective_tune(const Request& request,unsigned count,unsigned down_type,int form) {
    static const unsigned tune_env=[]{const char* v=::strix::levers::raw("STRIX_INTPREFILL_MOE_TUNE");
        const int n=v?std::atoi(v):82;return n>=0&&n<=65535?static_cast<unsigned>(n):0U;}();
    static const bool tune_automatic=::strix::levers::raw("STRIX_INTPREFILL_MOE_TUNE")==nullptr;
    // Forms 4..34 = tunes 1..31, forms 35..66 = tunes 64..95 (bit 6).
    // Bit 1 takes 128-assignment batches only when the prompt averages >= 96 assignments per expert: below that the
    // 64-assignment batches already hold most experts' rows (one dequantization either way) and half of the 16 waves
    // would have no rows.
    const bool f16=prefill_kernel_form(request,down_type,form)==PrefillKernelForm::f16_wmma;
    const unsigned tune_req=form>=4&&f16?static_cast<unsigned>(form<=34?form-3:form-3+32):tune_env;
    // qpf2k core2 bit 3 (STRIX_QPF2K_MOE 9/11/13/15): keep the 128-assignment batches of bit 1 at every T (same bits:
    // results do not depend on the batch composition). Never for GSQ experts (their kernels ignore STRIX_QPF2K_MOE).
    const bool q20=gsq_a8::gate_type(request.gate_type);
    const unsigned tune=(tune_req&2U)&&static_cast<unsigned long long>(count)*request.shape.top_k<96ULL*request.shape.experts&&
        !(!q20&&tune_req==82U&&(prefill_core2()&8U))?tune_req&~2U:tune_req;
    // MoE XOR rows (hip_moe_prefill_da16.inc): the automatic tune's 64-assignment form from 3072 rows, only where the DA16
    // chain runs (the dispatch predicate of enqueue_prefill); explicit tunes and forms are never rewritten.
    if(tune==80U&&tune_req==82U&&tune_automatic&&form<4&&!q20&&count>=prefill_xor64_min_rows&&prefill_da16()&&
       prefill_route()==14U&&prefill_core2()==0U&&prefill_small()==0U&&request.shape.rows<=max_rows&&request.shape.rows%64U==0U&&
       request.shape.hidden/64U>=5U&&request.shape.rows/64U>=5U&&prefill_xor64(qpf2k::gsq_model)) {
        static const bool witness=[]{std::fprintf(stderr,"qpf2k moe xor64 rows active\n");return true;}();(void)witness;
        return 88U;
    }
    return tune;
}
#endif
// Integer W4A4 routed experts (shared bodies moe_core/grouped_iu4a4_csr.hpp = the rot form, moe_core/hip_grouped_iu4_g64.hpp
// = the chain forms; selected by the caller through the shared expert GEMM table, Body::grouped_iu4a4; the form of the
// image picks the body; FAST / TURBO class, bits differ from every FP16 form). This file only
// adapts its rows: the FP16 prologue (clear, route checks, row status), the shared CSR with batches of the plan's tile rows
// (a CSR batch is a tile), and the view below. The caller merges the raw slot dots as for every other form.
struct W4a4View {
    static constexpr bool kTileAtATime = true;  // leave registers for the gather/scatter row maps
    PrefillRows rows;
    unsigned hidden,inter;
    float limit;      // SwiGLU clamp, +inf = none
    unsigned round_bf16;  // 1: each raw slot dot stored once-rounded to BF16 (PrefillRows::rawdots_bf16)
    // Rot form: destination row of a position = (row * dest_stride / 4 + slot * dest_width) / dest_unit, in units of
    // dest_unit floats (the raw slot dots of a full pass, the FP32 h of a gate / up only pass).
    std::uint64_t dest_stride=0;
    unsigned dest_width=0,dest_unit=1;
    __device__ __forceinline__ unsigned destination(unsigned pos) const {
        return static_cast<unsigned>((static_cast<std::uint64_t>(rows.csr.rows[pos])*(dest_stride/4U)+
            static_cast<std::uint64_t>(rows.csr.slots[pos])*dest_width)/dest_unit);
    }
    __device__ __forceinline__ void fail_plan() const { atomicOr(rows.csr.summary,projection_nonfinite); }
    __device__ __forceinline__ float activation(float g,float u) const {
        const auto c=strix::moe::swiglu_clamp(g,u,limit);  // +inf: every comparison false
        return (c.gate/(1.0F+expf(-c.gate)))*c.up;
    }
    __device__ __forceinline__ void slot_max(unsigned pos,float m) const {
        atomicMax(reinterpret_cast<unsigned*>(at(rows.down_sums,rows.csr.rows[pos]))+rows.csr.slots[pos],__float_as_uint(m));
    }
    __host__ __device__ __forceinline__ const unsigned* token_rows() const { return rows.csr.rows; }
    __device__ __forceinline__ unsigned tile_count() const {
        return (rows.csr.summary[0]&~projection_nonfinite)?0U:rows.csr.summary[2];
    }
    __device__ __forceinline__ strix::core::IU4GroupTile tile(unsigned t) const {
        const unsigned begin=rows.csr.begins[t];
        return {rows.csr.experts[t],begin,rows.csr.begins[t+1U]-begin};
    }
    __device__ __forceinline__ float input(unsigned r,unsigned k) const {
        return __uint_as_float(static_cast<unsigned>(reinterpret_cast<const unsigned short*>(at(rows.input,r))[k])<<16U);
    }
    __device__ __forceinline__ void fail_row(unsigned r) const {
        atomicOr(at(rows.status,r),projection_nonfinite);atomicOr(rows.csr.summary,projection_nonfinite);
    }
    __device__ __forceinline__ float activation(unsigned pos,float g,float u) const {
        const auto c=strix::moe::swiglu_clamp(g,u,limit);  // +inf: every comparison false
        const float hv=(c.gate/(1.0F+expf(-c.gate)))*c.up;
        if(!isfinite(g)||!isfinite(u)||!isfinite(hv))fail_row(rows.csr.rows[pos]);
        return hv;
    }
    __device__ __forceinline__ float* output(unsigned pos) const {
        return at(rows.rawdots,rows.csr.rows[pos])+rows.csr.slots[pos]*hidden;
    }
    __device__ __forceinline__ float round(float v) const {
        return round_bf16?::strix::ops::glu::epilogue<::strix::ops::glu::Round::bf16>(v,nullptr,0U):v;
    }
    // Gate / up only (the layer's down is the K-quant FP16 kernel): what the FP16 gate / up epilogue leaves for it, the
    // FP32 h of (row, slot) and the slot's max |h| word.
    __device__ __forceinline__ void store_activation(unsigned pos,unsigned col,const float (&h)[4]) const {
        const unsigned r=rows.csr.rows[pos],slot=rows.csr.slots[pos],lane=threadIdx.x&31U;
        float* out=at(rows.output,r)+slot*2U*inter+col+lane;
        float m=0.0F;
#pragma unroll
        for(unsigned j=0;j<4U;++j){out[32U*j]=h[j];m=fmaxf(m,fabsf(h[j]));}
        for(int stride=16;stride!=0;stride/=2)m=fmaxf(m,strix::hip_wave32_dpp::xor32(m,stride));
        if(lane==0U)atomicMax(reinterpret_cast<unsigned*>(at(rows.down_sums,r))+slot,__float_as_uint(m));
    }
};
// The W4A4 launch of one call: full pass (Down) or gate / up only, in the image's activation variant.
template<bool Down,class Between>
static ::strix::moe_core::grouped_iu4_g64::hip::Status launch_prefill_w4a4(const W4a4View& view,
    const ::strix::moe_core::grouped_iu4_g64::LayerImage& image,unsigned count,unsigned assignments,unsigned max_tiles,int plan,
    unsigned char* ws,hipStream_t stream,Between between) {
    namespace i4=::strix::moe_core::grouped_iu4_g64;
    const auto run=[&]<unsigned H,unsigned I>() {
        return image.activation==i4::Activation::plain
            ?i4::hip::launch<H,I,false,Down>(view,image,count,assignments,max_tiles,plan,ws,stream,between)
            :i4::hip::launch<H,I,true,Down>(view,image,count,assignments,max_tiles,plan,ws,stream,between);
    };
    static_assert(std::size(i4::kGeometries)==2U,"bind every geometry of the class here");
    return view.hidden==2048U?run.template operator()<2048U,512U>():run.template operator()<2560U,640U>();
}
struct W4a4Scratch { unsigned char* base=nullptr; std::size_t bytes=0; };
inline W4a4Scratch& w4a4_scratch(){static W4a4Scratch s;return s;}  // one object for parts 2 and 5
static unsigned w4a4_max_tiles(unsigned assignments,unsigned experts,unsigned cap) {
    return std::min(assignments,experts+(assignments+cap-1U)/cap);
}
// Rot form: the layer image as the shared binding reads it, and the destination rows of a strided FP32 view (row r at
// base + r * stride bytes, `width` floats per slot): whole 16-byte units when the view allows them (the epilogue then
// stores 16 bytes at a time), else single floats. ok = false: the view is not float-strided or past 32-bit row indices.
// A streamed layer (LayerImage::stream.scratch set) first encodes its codes into the shared layer scratch from the stored
// experts on `stream`, at its resident steps; the passes of one stream are ordered, so one scratch serves every layer.
#if STRIX_KR_PART(5)  // its stream encode instantiates the code kernels of the shared binding
static ::strix::moe_core::grouped_iu4a4_csr::Image w4a4_rot_image(const ::strix::moe_core::grouped_iu4_g64::LayerImage& im,
    hipStream_t stream) {
    namespace r4=::strix::moe_core::grouped_iu4a4_csr;
    const auto& st=im.stream;
    if(!st.scratch)return {im.codes[0],im.steps[0],im.codes[2],im.steps[1],im.gate_inv_s,im.experts,im.hidden,im.intermediate};
    const r4::hip::StoredExperts w{{st.gate,st.gate_up_expert_bytes,st.gate_up_row_bytes},{st.up,st.gate_up_expert_bytes,st.gate_up_row_bytes},
        {st.down,st.down_expert_bytes,st.down_row_bytes},st.gate_up_type,st.down_type,{st.gate_s,st.down_inv,st.down_s}};
    hip_check(r4::hip::enqueue_stream_gguf(w,im.experts,im.hidden,im.intermediate,im.down_a4,im.steps[0],st.scratch,stream),
        "W4A4 stream codes");
    return r4::stream_image(st.scratch,im.steps[0],im.experts,im.hidden,im.intermediate,im.down_a4,im.gate_inv_s);
}
#endif
struct W4a4Destination { float* base=nullptr; unsigned unit=1; bool ok=false; };
static W4a4Destination w4a4_destination(void* base,std::uint64_t stride,unsigned count,unsigned top_k,unsigned width) {
    W4a4Destination d{static_cast<float*>(base),1U,false};
    if(!base||stride%4U||reinterpret_cast<std::uintptr_t>(base)%4U||!count)return d;
    d.unit=(stride%16U==0U&&reinterpret_cast<std::uintptr_t>(base)%16U==0U&&width%4U==0U)?4U:1U;
    d.ok=(static_cast<std::uint64_t>(count-1U)*(stride/4U)+static_cast<std::uint64_t>(top_k)*width)/d.unit<=0xffffffffULL;
    return d;
}
static bool w4a4_rot(const ::strix::moe_core::grouped_iu4_g64::LayerImage& im) {
    return im.activation==::strix::moe_core::grouped_iu4_g64::Activation::rot;
}
// Slots per row the W4A4 pass admits: the CSR plan packs assignments at PrefillCsrPolicy::kTopK (10) per pool row, so a call
// of `count` rows x top_k needs ceil(count * top_k / 10) pool rows (checked per call against csr_mw_blocks_max, as for the
// K-quant envelope which already runs top-16); the callers reserve those rows (reserve_prefill_pools(ceil(rows*top_k/10))).
static constexpr unsigned w4a4_max_top_k=moe::kMaxExpandedTopK;
// Geometry: the chain forms are bound for the class list (i4::supported); the rot form takes any pair of widths the shared
// binding supports (grouped_iu4a4_csr::supported: multiples of 128). A call outside the list needs a rot image (checked at
// the enqueue, w4a4_geometry_ok).
static bool w4a4_geometry_class(unsigned hidden,unsigned intermediate) noexcept {
    namespace i4=::strix::moe_core::grouped_iu4_g64;
    return i4::supported(hidden,intermediate)||
        (i4::rot_shape(hidden,intermediate)&&::strix::moe_core::grouped_iu4a4_csr::supported(hidden,intermediate));
}
static bool w4a4_geometry_ok(const ::strix::moe_core::grouped_iu4_g64::LayerImage& image,unsigned hidden,unsigned intermediate) noexcept {
    return w4a4_rot(image)?w4a4_geometry_class(hidden,intermediate): ::strix::moe_core::grouped_iu4_g64::supported(hidden,intermediate);
}
#if STRIX_KR_PART(5)
bool prefill_w4a4_supported(const Request& request,unsigned count) noexcept {
    const auto& shape=request.shape;
    return w4a4_geometry_class(shape.hidden,shape.rows)&&request.input==InputKind::bf16&&count>=16U&&count%8U==0U&&
        count<=q51_known_rows::prefill_max_rows&&shape.top_k>=1U&&shape.top_k<=w4a4_max_top_k&&shape.experts>=1U&&shape.experts<=512U&&
        !std::isnan(request.swiglu_limit)&&(!std::isfinite(request.swiglu_limit)||request.swiglu_limit>0.0F);
}
bool prefill_w4a4_route(const Request& request,unsigned count,unsigned down_type,int form,bool down_a4) noexcept {
    if(!prefill_w4a4_supported(request,count))return false;
    if(down_a4)return true;
    const auto& shape=request.shape;
    return form==3&&(down_type==12U||down_type==13U||down_type==14U||shape.top_k>max_top_k||shape.rows>max_rows||
        std::isfinite(request.swiglu_limit))&&kquant_f16_weights_supported(request.gate_type,request.up_type,down_type)&&
        kquant_f16_geometry_supported({shape.hidden,shape.rows,shape.experts,shape.top_k});
}
void reserve_prefill_w4a4(unsigned rows,unsigned hidden,unsigned intermediate,unsigned experts,unsigned top_k) {
    namespace i4=::strix::moe_core::grouped_iu4_g64;
    if(!w4a4_geometry_class(hidden,intermediate)||rows<16U||!top_k||!experts)
        throw std::invalid_argument("W4A4 prefill rows: geometry outside the class");
    const unsigned assignments=rows*top_k;
    // Both plans: the plan follows each call's rows (64-row tiles need the longer list). One scratch for every form.
    const auto bytes=std::max(i4::workspace(rows,assignments,w4a4_max_tiles(assignments,experts,i4::tile_rows(1)),hidden,intermediate).bytes,
        ::strix::moe_core::grouped_iu4a4_csr::workspace(rows,assignments,hidden,intermediate).bytes);
    auto& s=w4a4_scratch();
    if(bytes>s.bytes) {
        if(s.base)hip_check(hipFree(s.base),"W4A4 prefill scratch free");
        s.base=nullptr;s.bytes=0;
        hip_check(hipMalloc(reinterpret_cast<void**>(&s.base),bytes),"W4A4 prefill scratch");
        s.bytes=bytes;
    }
}
void detail::enqueue_prefill_w4a4(const Request& request,const PrefillRows& rows,unsigned count,unsigned clear_words,
    const ::strix::moe_core::grouped_iu4_g64::LayerImage& image,hipStream_t stream) {
    namespace i4=::strix::moe_core::grouped_iu4_g64;
    const auto& shape=request.shape;
    if(!prefill_w4a4_supported(request,count)||clear_words>shape.hidden||image.experts!=shape.experts||!image.down_a4||
        !w4a4_geometry_ok(image,shape.hidden,shape.rows))
        throw std::invalid_argument("W4A4 prefill: geometry, rows or image outside the class");
    if(rows.route_bf16||rows.route_i8||prefill_route_prune_state().active())
        throw std::invalid_argument("W4A4 prefill: route BF16 / I8 and route prune are unsupported");
    const unsigned assignments=count*shape.top_k;
    const bool rot=w4a4_rot(image);
    namespace r4=::strix::moe_core::grouped_iu4a4_csr;
    const int plan=i4::plan(assignments,shape.experts);
    const unsigned cap=rot?r4::kTileRows:i4::tile_rows(plan),max_tiles=w4a4_max_tiles(assignments,shape.experts,cap);
    const auto& scratch=w4a4_scratch();
    const auto dest=w4a4_destination(rows.rawdots.base,rows.rawdots.stride,count,shape.top_k,shape.hidden);
    if(!scratch.base||(rot?r4::workspace(count,assignments,shape.hidden,shape.rows).bytes:
        i4::workspace(count,assignments,max_tiles,shape.hidden,shape.rows).bytes)>scratch.bytes)
        throw std::invalid_argument("W4A4 prefill: workspace not reserved for these rows (reserve_prefill_w4a4)");
    if(rot&&!dest.ok)throw std::invalid_argument("W4A4 prefill: the raw slot dot rows are not a float-strided view");
    static const bool witness=[&]{std::fprintf(stderr,"MoE prefill rows: integer W4A4 %s body, gate/up and down (%s)%s, image %s\n",
        rot?"g32":"g64",rot?"grouped-iu4a4-rot":std::string(i4::identity(image.activation)).c_str(),
        image.smooth_down?", calibrated down smoothing folded":"",image.stream.scratch?"streamed per pass":"resident");return true;}();
    (void)witness;
    (void)prefill_pool_owner().rows(count);
    hip_check(hipPeekAtLastError(),"W4A4 prefill prologue stale error");
    detail::launch_f16_prefill_prologue(rows,count,shape.hidden,shape.top_k,shape.experts,clear_words,static_cast<uint4*>(nullptr),stream);
    hip_check(hipGetLastError(),"W4A4 prefill prologue");
    const unsigned blocks=PrefillCsrPlan::blocks_for(count,shape.top_k);
    if(blocks==0U||blocks>csr_mw_blocks_max())
        throw std::invalid_argument("W4A4 prefill: CSR multi-CTA block count out of range (reserve ceil(rows * top_k / 10) pool rows)");
    detail::enqueue_prefill_csr(rows,count,shape.experts,shape.top_k,cap,stream,false,false,"W4A4 prefill CSR");
    prefill_stage_reached(1U,stream);
    W4a4View view{rows,shape.hidden,shape.rows,request.swiglu_limit,rows.rawdots_bf16?1U:0U};
    if(rot) {
        view.dest_stride=rows.rawdots.stride;view.dest_width=shape.hidden;view.dest_unit=dest.unit;
        const auto status=r4::hip::launch(view,w4a4_rot_image(image,stream),count,assignments,max_tiles,true,{dest.base,dest.unit},
            scratch.base,stream,[&]{prefill_stage_reached(2U,stream);});
        hip_check(status.status,status.stage);
        return;
    }
    const auto status=launch_prefill_w4a4<true>(view,image,count,assignments,max_tiles,plan,scratch.base,stream,
        [&]{prefill_stage_reached(2U,stream);});
    hip_check(status.status,status.stage);
}
// Gate / up of the K-quant envelope on the W4A4 bodies (enqueue_prefill_kquant, part 2): the envelope enqueued the prologue
// and the CSR; its down reads the FP32 h and max |h| words these launches leave.
void detail::kquant_w4a4_gate_rot(const Request& request,const PrefillRows& rows,unsigned count,unsigned assignments,unsigned batches,
    unsigned cap,const ::strix::moe_core::grouped_iu4_g64::LayerImage& image,hipStream_t stream) {
    const auto& shape=request.shape;const auto* w4a4_gate=&image;
            // Rot form: a CSR batch (64 or 128 assignments) is a tile of the grouped GEMM; h goes straight to the FP32 rows
            // the down of this envelope reads, then one launch leaves the max |h| word of each slot.
            namespace r4=::strix::moe_core::grouped_iu4a4_csr;
            const auto& scratch=w4a4_scratch();
            const auto dest=w4a4_destination(rows.output.base,rows.output.stride,count,shape.top_k,2U*shape.rows);
            if(cap>r4::kTileRows||!dest.ok||!scratch.base||r4::workspace(count,assignments,shape.hidden,shape.rows).bytes>scratch.bytes)
                throw std::invalid_argument("A8 prefill K-quant envelope: W4A4 gate/up workspace not reserved (reserve_prefill_w4a4)");
            static const bool witness=[&]{std::fprintf(stderr,"MoE prefill rows: integer W4A4 g32 body, gate/up only (grouped-iu4a4-rot); "
                "down on the K-quant FP16 kernel\n");return true;}();
            (void)witness;
            W4a4View view{rows,shape.hidden,shape.rows,request.swiglu_limit,0U};
            view.dest_stride=rows.output.stride;view.dest_width=2U*shape.rows;view.dest_unit=dest.unit;
            const auto status=r4::hip::launch(view,w4a4_rot_image(*w4a4_gate,stream),count,assignments,batches,false,{dest.base,dest.unit},
                scratch.base,stream,[]{});
            hip_check(status.status,status.stage);
}
void detail::kquant_w4a4_gate_g64(const Request& request,const PrefillRows& rows,unsigned count,unsigned assignments,unsigned batches,
    unsigned cap,const ::strix::moe_core::grouped_iu4_g64::LayerImage& image,hipStream_t stream) {
    const auto& shape=request.shape;const auto* w4a4_gate=&image;
            namespace i4=::strix::moe_core::grouped_iu4_g64;
            // A CSR batch is a tile: the batch cap of the envelope (64 or 128 assignments) is the tile rows of the plan.
            const int plan=cap==i4::tile_rows(2)?2:1;
            const auto& scratch=w4a4_scratch();
            if(cap!=i4::tile_rows(plan)||!scratch.base||i4::workspace(count,assignments,batches,shape.hidden,shape.rows).bytes>scratch.bytes)
                throw std::invalid_argument("A8 prefill K-quant envelope: W4A4 gate/up workspace not reserved (reserve_prefill_w4a4)");
            static const bool witness=[&]{std::fprintf(stderr,"MoE prefill rows: integer W4A4 g64 body, gate/up only (%s); "
                "down on the K-quant FP16 kernel\n",std::string(i4::identity(w4a4_gate->activation)).c_str());return true;}();
            (void)witness;
            const W4a4View view{rows,shape.hidden,shape.rows,request.swiglu_limit,0U};
            const auto status=launch_prefill_w4a4<false>(view,*w4a4_gate,count,assignments,batches,plan,scratch.base,stream,[]{});
            hip_check(status.status,status.stage);
}
#endif
#if STRIX_KR_PART(2)
// K-quant envelope of the f16x grouped prefill (Q4_K gate/up, Q4_K / Q6_K down, top-16 of 512,
// I 1536, SwiGLU clamp). Envelope = the C1 one (moe_q4k_a8_contract.hpp: rows <= c1_max_rows, top_k <= c1_max_top_k). It runs
// the plain f16x schedule (prologue with the FP16 A image, shared CSR, gate/up, K-quant down; tune 82, or 80 below 96
// assignments per expert, the rule of prefill_effective_tune). The qpf2k schedule levers (ROUTE, DA16, certificate, core2,
// SMALL, DIRECT_B, tiers, TILE64, P1) size LDS, images or tables by max_rows / max_top_k (:2644, :1984, :2238) or are qualified
// on the Qwen geometry only: the unsupported organizations emit a witness. Route I8 and route pruning are refused.
// The caller merges slot dots (rawdots[r][slot*hidden + o]), in FP32 or from the compact BF16 epilogue. CSR capacity
// is reserve_prefill_pools(rows) x 10 assignments: a top-16 caller reserves ceil(rows * 16 / 10).
// Set by the prompt adapter around a call whose rows the calibration tap records (enqueue_kquant_prompt).
static bool& prefill_tap_plain(){static thread_local bool on=false;return on;}
void detail::enqueue_prefill_kquant(const Request& request,const PrefillRows& rows,unsigned count,unsigned clear_words,
    const unsigned char* gate,const unsigned char* up,unsigned down_type,const unsigned char* down_weights,hipStream_t stream,int form,
    const ::strix::moe_core::grouped_iu4_g64::LayerImage* w4a4_gate) {
    const auto& shape=request.shape;
    const bool clamp=std::isfinite(request.swiglu_limit);
    // w4a4_gate: gate / up on the integer W4A4 g64 body (an image without down, LayerMode::gate_up); its epilogue leaves
    // the FP32 h and max |h| words this envelope's down reads. Plain down only: no DA16 image, no panels, no A8 gate.
    if(w4a4_gate&&(w4a4_gate->down_a4||form!=3||!prefill_w4a4_supported(request,count)||w4a4_gate->experts!=shape.experts||
        rows.route_bf16||!w4a4_geometry_ok(*w4a4_gate,shape.hidden,shape.rows)))
        throw std::invalid_argument("A8 prefill K-quant envelope: W4A4 gate/up image, form or rows outside the class");
    // Weight traits: gate/up Q4_K or Q5_K (one type for both), down Q4_K / Q5_K / Q6_K, any layer mix of them.
    if(!kquant_f16_weights_supported(request.gate_type,request.up_type,down_type))
        throw std::invalid_argument("A8 prefill K-quant envelope: Q4_K / Q5_K gate/up with Q4_K / Q5_K / Q6_K down only");
    const bool gate_q5k=request.gate_type==13U;
    if(!gate||!up||!down_weights||count<16U||count%8U||count>q51_known_rows::prefill_max_rows||
       !kquant_f16_geometry_supported({shape.hidden,shape.rows,shape.experts,shape.top_k})||
       std::isnan(request.swiglu_limit)||(clamp&&!(request.swiglu_limit>0.0F))||clear_words>shape.hidden)
        throw std::invalid_argument("A8 prefill K-quant envelope geometry is invalid");
    if(request.input!=InputKind::bf16)throw std::invalid_argument("A8 prefill K-quant envelope requires BF16 input rows");
    const bool gate_a8=form==kquant_gate_a8_form;
    const bool code_operand=form==kquant_bf16_code_form;
    const bool compact_activation=form==kquant_bf16_activation_form;
    // bf16h (moe-kquant-bf16-activation-da16-v2, strix/moe_kquant_activation_plan.hpp): gate/up stores h packed BF16 and
    // writes the DA16 image from it; the standard prologue and the down are the incumbent DA16 schedule's.
    const bool bf16h=form==kquant_bf16_activation_da16_form;
    if((compact_activation||bf16h)&&(clamp||w4a4_gate||(compact_activation&&rows.rawdots_bf16)||!rows.code_activation_bf16||
        rows.output.stride<static_cast<std::uint64_t>(shape.top_k)*shape.rows*2U||
        rows.output.stride%16U!=0U||reinterpret_cast<std::uintptr_t>(rows.output.base)%16U!=0U||
        !rows.output.base))
        throw std::invalid_argument("Compact BF16 SwiGLU requires the plain FP16 gate/up and BF16 code-scale or DA16 FP16 down");
    if(code_operand&&(clamp||rows.rawdots_bf16))
        throw std::invalid_argument("BF16 code prefill requires unclamped gate/up and FP32 or compact BF16 slot dots");
    if(form!=3&&!gate_a8&&!code_operand&&!compact_activation&&!bf16h)throw std::invalid_argument("A8 prefill K-quant envelope: unsupported form");
    // The Q5_K gate/up trait is bound on the unclamped f16x entries (plain and DA16); the clamped entries are Q4_K only.
    if(gate_q5k&&(gate_a8||clamp))
        throw std::invalid_argument("A8 prefill K-quant envelope: Q5_K gate/up runs the unclamped FP16 form only");
    if(gate_a8&&!kquant_gate_a8_supported(shape.hidden,shape.rows,shape.experts,shape.top_k,count,
        request.gate_type,request.up_type,down_type))
        throw std::invalid_argument("A8 prefill K-quant envelope: unsupported A8 gate/up geometry");
    if(rows.route_i8||prefill_route_prune_state().active())
        throw std::invalid_argument("A8 prefill K-quant envelope: route I8 and route prune are unsupported");
    if(rows.route_bf16&&(!rows.rawdots.base||rows.rawdots.stride%alignof(float)!=0U||
        rows.rawdots.stride<strix::moe_route_row_bytes(shape.hidden,shape.top_k,true)))
        throw std::invalid_argument("A8 prefill K-quant envelope: invalid BF16 slot image");
    if(prefill_route()!=0U||prefill_core2()!=0U||prefill_small()!=0U||direct_b_requested()||prefill_tiers()!=0) {
        static const bool witness=[]{std::fprintf(stderr,"qpf2k MoE K-quant envelope: plain f16x schedule (ROUTE / core2 / "
            "SMALL / DIRECT_B / tiers not applied: sized by max_rows / max_top_k)\n");return true;}();
        (void)witness;
    }
    // DA16 uses the same CSR-ordered image for both operands. FP16 needs the last-tile conversion and arrival
    // counters. BF16 code rounds during each tile's epilogue and writes its columns directly into the image.
    const std::uint64_t image_halves=static_cast<std::uint64_t>(count)*shape.top_k*shape.rows;
    const bool down_a8=gate_a8&&kquant_down_uses_a8(down_type);
    // tap: the calibration capture reads the FP32 h rows of the plain schedule (no DA16 image, no panels).
    const bool tap=prefill_tap_plain();
    const bool want_da16=!gate_a8&&!w4a4_gate&&!tap&&!compact_activation&&prefill_da16_kquant();
    const bool da16=want_da16&&da16_image_width()>=shape.rows&&
        image_halves*2U<=da16_image_bytes()&&shape.rows%64U==0U;
    // The packed h has no plain down: its caller admits the form only where the image fits (kquant_prompt_bf16h).
    if(bf16h&&!da16)throw std::invalid_argument("Packed BF16 SwiGLU with the FP16 down requires the DA16 image");
    if(want_da16&&!da16) {
        static const bool witness=[]{std::fprintf(stderr,"qpf2k MoE K-quant envelope: DA16 image not reserved for this width "
            "(reserve_prefill_pools(rows, I)): plain down\n");return true;}();
        (void)witness;
    }
    direct_b_reason()=direct_b_requested()?"format":"off";
    (void)prefill_pool_owner().rows(count);
    hip_check(hipPeekAtLastError(),"FP16 prefill prologue stale error");
    namespace panels=strix::core::wmma_panel;
    using panels::WeightClass;
    using panels::Width;
    constexpr auto small=Width::rows64,wide=Width::rows128;
    constexpr unsigned PanelTune=80U; // panel traits use the same decoder and FP16 image bits as tune 80
    constexpr auto gate_class=WeightClass::gate_up_q4k;
    using Gate64=F16GroupedPanel<gate_class,small>;
    using Gate128=F16GroupedPanel<gate_class,wide>;
    constexpr unsigned CodeTune=64U; // BF16 gate/up input, no FP16 input row
    using CodeGate=Bf16CodeGroupedPanel<gate_class,small>;
    const bool wide_code=code_operand&&[] {
        static const bool enabled = [] {
            const auto* legacy = strix::envcfg::lookup_unrecorded("STRIX_PREFILL_MOE_BF16_CODE_TILE");
            const bool select_wide = strix::envcfg::flag("STRIX_PREFILL_MOE_BF16_CODE_TILE_128", false, strix::EnvFlagMatch::exact);
            return legacy && *legacy ? strix::envcfg::choice("STRIX_PREFILL_MOE_BF16_CODE_TILE", {"32", "128"}, 0) == 1 : select_wide;
        }();
        return enabled;
    }();
    const unsigned code_routes=wide_code?moe_prompt_pass::code_tile_rows(count,shape.top_k,shape.experts):CodeGate::Batch;
    if(wide_code) {
        static std::atomic<unsigned> witnessed{0U};
        const unsigned bit=code_routes==128U?2U:1U;
        if(!(witnessed.fetch_or(bit,std::memory_order_relaxed)&bit))
            std::fprintf(stderr,"MoE BF16 code tile: requested=128 effective=%u rows=%u experts=%u top_k=%u\n",
                code_routes,count,shape.experts,shape.top_k);
    }
    unsigned code_processors = 0U;
    if (code_operand) {
        static const bool persistent = strix::envcfg::flag("STRIX_PREFILL_MOE_BF16_CODE_PERSISTENT", false, strix::EnvFlagMatch::exact);
        if (persistent) {
            struct DeviceProcessors { int device = -1; unsigned count = 0U; };
            static thread_local DeviceProcessors cached;
            int device_id = -1;
            hip_check(hipGetDevice(&device_id), "MoE persistent schedule device");
            if (cached.device != device_id) {
                int processors = 0;
                hip_check(hipDeviceGetAttribute(&processors, hipDeviceAttributeMultiprocessorCount, device_id),
                          "MoE persistent schedule processor count");
                cached = {device_id, processors > 0 ? static_cast<unsigned>(processors) : 0U};
            }
            code_processors = cached.count;
        }
    }
    Width gate_panel=code_operand?small:Width::legacy,down_panel=gate_panel;
    if(code_operand) {
        static const bool witness=[] {
            using Stage=CodeGate::Stage;
            constexpr auto linear=kquant_code::panel_lds_census(Stage::pitch/8U,false);
            constexpr auto swizzle=kquant_code::panel_lds_census(Stage::pitch/8U,true);
            std::fprintf(stderr,"MoE BF16 code LDS: layout=linear pitch_bytes=%u "
                "modeled_b128_peak(read,gate_a,down_a,b)=%u,%u,%u,%u xor=%u,%u,%u,%u device_census=pending\n",
                2U*Stage::pitch,linear.reads,linear.gate_writes,linear.down_writes,linear.code_writes,
                swizzle.reads,swizzle.gate_writes,swizzle.down_writes,swizzle.code_writes);
            return true;
        }();
        (void)witness;
    }
    const auto select_down=[&]<unsigned Type,bool Round,bool Image,bool Compact=false>() {
        constexpr auto weight=Type==14U?WeightClass::down_q6k:WeightClass::down_q4k;  // Q5_K: the Q4_K panel class
        using Small=F16GroupedPanel<weight,small>;
        using Wide=F16GroupedPanel<weight,wide>;
        return panels::hip::select<weight,down_prefill_f16x_kq<Type,PanelTune,Round,Image,Small,Compact>,
            down_prefill_f16x_kq<Type,PanelTune,Round,Image,Wide,Compact>>(Type==14U?"down_q6k":Type==13U?"down_q5k":"down_q4k",
            shape.hidden,shape.rows,count);
    };
    const auto select_down_store=[&]<unsigned Type>() {
        if(rows.route_bf16) {
            if(da16) return select_down.template operator()<Type,false,true,true>();
            return select_down.template operator()<Type,false,false,true>();
        }
        if(da16)
            return rows.rawdots_bf16?select_down.template operator()<Type,true,true>():select_down.template operator()<Type,false,true>();
        return rows.rawdots_bf16?select_down.template operator()<Type,true,false>():select_down.template operator()<Type,false,false>();
    };
    const unsigned assignments=count*shape.top_k;
    const unsigned panel_batches=shape.experts+(assignments+Gate64::Batch-1U)/Gate64::Batch;
    if(!code_operand&&!w4a4_gate&&!tap&&panels::hip::requested()!=Width::legacy&&(!da16||panel_batches<=da16_counter_words())) {
        if(da16) {
            if(clamp) gate_panel=panels::hip::select<gate_class,project_quantized_prefill_f16x_clamped_da16<PanelTune,Gate64>,
                project_quantized_prefill_f16x_clamped_da16<PanelTune,Gate128>>("gate_up_q4k_clamped_da16",shape.rows,shape.hidden,count);
            else if(bf16h&&gate_q5k) gate_panel=panels::hip::select<gate_class,project_quantized_prefill_f16x_da16_bf16h<true,PanelTune,Gate64>,
                project_quantized_prefill_f16x_da16_bf16h<true,PanelTune,Gate128>>("gate_up_q5k_da16_bf16h",shape.rows,shape.hidden,count);
            else if(bf16h) gate_panel=panels::hip::select<gate_class,project_quantized_prefill_f16x_da16_bf16h<false,PanelTune,Gate64>,
                project_quantized_prefill_f16x_da16_bf16h<false,PanelTune,Gate128>>("gate_up_q4k_da16_bf16h",shape.rows,shape.hidden,count);
            else if(gate_q5k) gate_panel=panels::hip::select<gate_class,project_quantized_prefill_f16x_da16_mg<true,PanelTune,Gate64>,
                project_quantized_prefill_f16x_da16_mg<true,PanelTune,Gate128>>("gate_up_q5k_da16",shape.rows,shape.hidden,count);
            else gate_panel=panels::hip::select<gate_class,project_quantized_prefill_f16x_da16_mg<false,PanelTune,Gate64>,
                project_quantized_prefill_f16x_da16_mg<false,PanelTune,Gate128>>("gate_up_q4k_da16",shape.rows,shape.hidden,count);
        } else {
            if(clamp) gate_panel=panels::hip::select<gate_class,project_quantized_prefill_f16x_clamped<false,PanelTune,Gate64>,
                project_quantized_prefill_f16x_clamped<false,PanelTune,Gate128>>("gate_up_q4k_clamped",shape.rows,shape.hidden,count);
            else if(gate_q5k) gate_panel=panels::hip::select<gate_class,project_quantized_prefill_f16x<true,PanelTune,0U,true,Gate64>,
                project_quantized_prefill_f16x<true,PanelTune,0U,true,Gate128>>("gate_up_q5k",shape.rows,shape.hidden,count);
            else gate_panel=panels::hip::select<gate_class,project_quantized_prefill_f16x<false,PanelTune,0U,true,Gate64>,
                project_quantized_prefill_f16x<false,PanelTune,0U,true,Gate128>>("gate_up_q4k",shape.rows,shape.hidden,count);
        }
        down_panel=down_type==14U?select_down_store.template operator()<14U>():
            down_type==13U?select_down_store.template operator()<13U>():select_down_store.template operator()<12U>();
    }
    const auto run=[&]<unsigned Tune>() {
        using Tile=F16Tile<Tune>;
        constexpr unsigned Threads=Tile::Threads,Outs=Tile::Columns/2U;
        const unsigned cap=code_operand?code_routes:
            gate_panel==Width::legacy&&down_panel==Width::legacy?Tile::Batch:Gate64::Batch;
        prefill_last_tune_value()=code_operand?CodeTune:Tune;
        uint4* a16=nullptr;
        if(gate_a8) {
            enqueue_prefill_prologue(request,rows,count,clear_words,stream,true);
            if(!down_a8)
                hip_check(hipMemset2DAsync(rows.down_sums.base,rows.down_sums.stride,0,shape.top_k*sizeof(unsigned),count,stream),
                    "A8 prefill K-quant down maxima clear");
        } else {
            if(!code_operand)a16=f16_prefill_a16();
            if(compact_activation) {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(f16_prefill_prologue<false,false>),dim3(count),dim3(256),0,stream,
                    rows,shape.hidden,shape.top_k,shape.experts,clear_words,a16);
            } else {
                detail::launch_f16_prefill_prologue(rows,count,shape.hidden,shape.top_k,shape.experts,clear_words,a16,stream);
            }
            hip_check(hipGetLastError(),"FP16 prefill prologue (K-quant envelope)");
        }
        const unsigned blocks=PrefillCsrPlan::blocks_for(count,shape.top_k);
        if(blocks==0U||blocks>csr_mw_blocks_max())
            throw std::invalid_argument("qpf2k CSR multi-CTA block count out of range (K-quant envelope: reserve ceil(rows * top_k / 10) pool rows)");
        detail::enqueue_prefill_csr(rows,count,shape.experts,shape.top_k,cap,stream,false,false,"A8 prefill CSR (K-quant envelope)");
        prefill_stage_reached(1U,stream);
        const unsigned batches=std::min(assignments,shape.experts+(assignments+cap-1U)/cap);
        const dim3 project_grid(shape.rows/Outs,batches),down_grid(shape.hidden/Tile::Columns,batches);
        unsigned* arrive=nullptr;uint4* image=nullptr;
        if(da16) {
            prefill_da16_flag()=true;
            image=da16_image();
            if(code_operand) {
                static const bool witness=[]{std::fprintf(stderr,"qpf2k MoE K-quant envelope: da16 active (BF16 code)\n");return true;}();
                (void)witness;
            } else {
                if(batches>da16_counter_words())throw std::invalid_argument("A8 prefill K-quant envelope: DA16 batch counters exceed the pool");
                static const bool witness=[]{std::fprintf(stderr,"qpf2k MoE K-quant envelope: da16 active\n");return true;}();(void)witness;
                if(bf16h) {
                    static const bool packed=[]{std::fprintf(stderr,"qpf2k MoE K-quant envelope: da16 image from packed BF16 h\n");return true;}();
                    (void)packed;
                }
                arrive=da16_counters();
                hip_check(hipMemsetAsync(arrive,0,static_cast<std::size_t>(batches)*sizeof(unsigned),stream),"K-quant envelope DA16 counters clear");
            }
        }
        const auto launch_gate_panel=[&]<class Panel>() {
            const dim3 grid(shape.rows/Panel::outputs,batches);
            if(da16&&clamp) {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x_clamped_da16<PanelTune,Panel>),
                    grid,dim3(Panel::Threads),0,stream,gate,up,rows,shape.hidden,shape.rows,a16,arrive,image,request.swiglu_limit);
            } else if(clamp) {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x_clamped<false,PanelTune,Panel>),
                    grid,dim3(Panel::Threads),0,stream,gate,up,rows,shape.hidden,shape.rows,a16,request.swiglu_limit);
            } else {
                const auto launch=[&]<bool Q5K>() {
                    if(bf16h) {
                        constexpr auto kernel=project_quantized_prefill_f16x_da16_bf16h<Q5K,PanelTune,Panel>;
                        prefill_resources<kernel,Panel::Threads>(Q5K?"gate_up_q5k_da16_bf16h":"gate_up_q4k_da16_bf16h",PanelTune);
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout,kernel,grid,dim3(Panel::Threads),0,stream,gate,up,rows,shape.hidden,shape.rows,a16,arrive,image);
                    }
                    else if(da16) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x_da16_mg<Q5K,PanelTune,Panel>),
                        grid,dim3(Panel::Threads),0,stream,gate,up,rows,shape.hidden,shape.rows,a16,arrive,image);
                    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x<Q5K,PanelTune,0U,true,Panel>),
                        grid,dim3(Panel::Threads),0,stream,gate,up,rows,shape.hidden,shape.rows,a16);
                };
                if(gate_q5k)launch.template operator()<true>();else launch.template operator()<false>();
            }
        };
        if(compact_activation) {
            const auto gate_compact=[&]<class Panel,unsigned GateTune>() {
                const auto launch=[&]<bool Q5K>() {
                    constexpr auto kernel=project_quantized_prefill_f16x<Q5K,GateTune,0U,true,Panel,false,false,true>;
                    prefill_resources<kernel,Panel::Threads>("gate_up_bf16_activation",GateTune);
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel,dim3(shape.rows/(Panel::Columns/2U),batches),dim3(Panel::Threads),0,stream,
                        gate,up,rows,shape.hidden,shape.rows,a16);
                };
                if(gate_q5k)launch.template operator()<true>();else launch.template operator()<false>();
            };
            if(gate_panel==wide)gate_compact.template operator()<Gate128,PanelTune>();
            else if(gate_panel==small)gate_compact.template operator()<Gate64,PanelTune>();
            else gate_compact.template operator()<F16TileX<Tune,0U>,Tune>();
        }
        else if(w4a4_gate&&w4a4_rot(*w4a4_gate))detail::kquant_w4a4_gate_rot(request,rows,count,assignments,batches,cap,*w4a4_gate,stream);
        else if(w4a4_gate)detail::kquant_w4a4_gate_g64(request,rows,count,assignments,batches,cap,*w4a4_gate,stream);
        else if(gate_a8) {
            constexpr unsigned Waves=8U,Columns=8U*Waves;
            const dim3 grid(batches,shape.rows/Columns,cap/wmma_batch);
            const auto project=[&]<bool FloatDown>() {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_wmma<false,Waves,true,FloatDown>),grid,dim3(32U*Waves),0,stream,
                    gate,up,rows,shape.hidden,shape.rows,request.swiglu_limit);
            };
            if(down_a8)project.template operator()<false>();
            else project.template operator()<true>();
        }
        else if(code_operand) {
            const auto code=[&]<bool Q5K,unsigned Routes>() {
                using Panel=Bf16CodeGroupedPanel<gate_class,small,Routes>;
                const unsigned column_tiles = shape.rows / Panel::outputs;
                const unsigned workers = moe_prompt_pass::persistent_batch_workers(batches, column_tiles, code_processors);
                const dim3 grid(column_tiles, workers);
                const auto launch=[&]<bool Image,bool Persistent>() {
                    constexpr auto kernel=project_quantized_prefill_f16x<Q5K,CodeTune,0U,false,Panel,Persistent,Image>;
                    prefill_resources<kernel,Panel::Threads>(Persistent?"gate_up_bf16_code_persistent":"gate_up_bf16_code",Routes);
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, grid, dim3(Panel::Threads), 0, stream,
                        gate,up,rows,shape.hidden,shape.rows,image);
                };
                const auto schedule=[&]<bool Image>() {
                    if(workers<batches)launch.template operator()<Image,true>();
                    else launch.template operator()<Image,false>();
                };
                if(da16)schedule.template operator()<true>();
                else schedule.template operator()<false>();
            };
            const auto launch_code=[&]<unsigned Routes>() {
                if(gate_q5k)code.template operator()<true,Routes>();else code.template operator()<false,Routes>();
            };
            if(code_routes==128U)launch_code.template operator()<128U>();
            else launch_code.template operator()<CodeGate::Batch>();
        }
        else if(gate_panel==wide) launch_gate_panel.template operator()<Gate128>();
        else if(gate_panel==small) launch_gate_panel.template operator()<Gate64>();
        else if(da16&&clamp) {
            prefill_resources<project_quantized_prefill_f16x_clamped_da16<Tune>,Threads>("gate_up_q4k_clamped_da16",Tune);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x_clamped_da16<Tune>),project_grid,dim3(Threads),0,stream,
                gate,up,rows,shape.hidden,shape.rows,a16,arrive,image,request.swiglu_limit);
        } else if(clamp) {
            prefill_resources<project_quantized_prefill_f16x_clamped<false,Tune>,Threads>("gate_up_q4k_clamped",Tune);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x_clamped<false,Tune>),project_grid,dim3(Threads),0,stream,
                gate,up,rows,shape.hidden,shape.rows,a16,request.swiglu_limit);
        } else {
            // Q5K: the gate/up weight trait of the same body (qh fifth bit; header reuse covers the qh words).
            const auto launch=[&]<bool Q5K>() {
                if(bf16h) {
                    constexpr auto kernel=project_quantized_prefill_f16x_da16_bf16h<Q5K,Tune>;
                    prefill_resources<kernel,Threads>(Q5K?"gate_up_q5k_da16_bf16h":"gate_up_q4k_da16_bf16h",Tune);
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,kernel,project_grid,dim3(Threads),0,stream,gate,up,rows,shape.hidden,shape.rows,a16,arrive,image);
                    return;
                }
                if(da16) {
                    // project_quantized_prefill_f16x_da16_mg: the base body with the header reuse (= the plain envelope's) + the image.
                    // The instantiation is part 4's (the DA16 schedules of tunes 80 / 82): its launcher, same resources line.
                    detail::launch_f16x_da16_mg(Q5K,Tune,project_grid,stream,gate,up,rows,shape.hidden,shape.rows,a16,arrive,image,
                        prefill_h_fp16(shape.rows));
                    return;
                }
                // Header reuse (template flag HdrReuse): the same body and bytes as the clamped entry's.
                prefill_resources<project_quantized_prefill_f16x<Q5K,Tune,0U,true>,Threads>(Q5K?"gate_up_q5k":"gate_up_q4k",Tune);
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x<Q5K,Tune,0U,true>),project_grid,dim3(Threads),0,stream,
                    gate,up,rows,shape.hidden,shape.rows,a16);
            };
            if(gate_q5k)launch.template operator()<true>();else launch.template operator()<false>();
        }
        hip_check(hipGetLastError(),"FP16 prefill WMMA gate/up projection (K-quant envelope)");
        prefill_stage_reached(2U,stream);
        if(down_a8) {
            constexpr unsigned Waves=8U,Columns=16U*Waves;
            const dim3 grid(batches,shape.hidden/Columns,cap/wmma_batch);
            const auto down=[&]<bool Round,bool Compact=false>() {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_wmma<false,Waves,true,Round,Compact>),grid,dim3(32U*Waves),0,stream,
                    down_weights,rows,shape.hidden,shape.rows);
            };
            if(rows.route_bf16)down.template operator()<false,true>();
            else if(rows.rawdots_bf16)down.template operator()<true>();
            else down.template operator()<false>();
            hip_check(hipGetLastError(),"A8 prefill WMMA Q4_K down");
            return;
        }
        // rows.rawdots_bf16: the same kernel stores each raw slot dot once-rounded to BF16 (the caller's epilogue pass goes).
        const auto down=[&]<unsigned Type,bool Round,bool Compact=false>(const char* name) {
            // Q5_K (13) shares the Q4_K panel class: 16-B aligned superblocks, the same tile geometry.
            constexpr auto weight=Type==14U?WeightClass::down_q6k:WeightClass::down_q4k;
            const auto launch_panel=[&]<Width W>() {
                using Panel=F16GroupedPanel<weight,W>;
                const dim3 grid(shape.hidden/Panel::outputs,batches);
                if(da16) {
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16x_kq<Type,PanelTune,Round,true,Panel,Compact>),
                        grid,dim3(Panel::Threads),0,stream,down_weights,rows,shape.hidden,shape.rows,static_cast<const uint4*>(image));
                } else {
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16x_kq<Type,PanelTune,Round,false,Panel,Compact>),
                        grid,dim3(Panel::Threads),0,stream,down_weights,rows,shape.hidden,shape.rows,static_cast<const uint4*>(nullptr));
                }
            };
            if constexpr(!Round) if(compact_activation) {
                // Use the incumbent output width so compact h also halves the input bytes
                // issued by the down grid, including repeated reads across its column tiles.
                const auto launch=[&]<unsigned Routes,unsigned Columns>() {
                    using Panel=Bf16CodeGroupedPanel<weight,small,Routes,Columns>;
                    constexpr auto kernel=down_prefill_f16x_kq<Type,CodeTune,false,false,Panel,Compact,false,true>;
                    prefill_resources<kernel,Panel::Threads>("down_bf16_activation",Routes);
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout,kernel,dim3(shape.hidden/Columns,batches),dim3(Panel::Threads),0,stream,
                        down_weights,rows,shape.hidden,shape.rows,static_cast<const uint4*>(nullptr));
                };
                if(cap==128U)launch.template operator()<128U,Tile::Columns>();
                else if(cap==64U)launch.template operator()<64U,Tile::Columns>();
                else if(down_panel==wide)launch.template operator()<CodeGate::Batch,128U>();
                else if(down_panel==small)launch.template operator()<CodeGate::Batch,64U>();
                else launch.template operator()<CodeGate::Batch,Tile::Columns>();
                return;
            }
            if constexpr(!Round) if(code_operand) {
                const auto code=[&]<unsigned Routes>() {
                    using Panel=Bf16CodeGroupedPanel<weight,small,Routes>;
                    const unsigned column_tiles = shape.hidden / Panel::outputs;
                    const unsigned workers = moe_prompt_pass::persistent_batch_workers(batches, column_tiles, code_processors);
                    const dim3 grid(column_tiles, workers);
                    const auto launch=[&]<bool Image,bool Persistent>() {
                        constexpr auto kernel=down_prefill_f16x_kq<Type,CodeTune,Round,Image,Panel,Compact,Persistent>;
                        prefill_resources<kernel,Panel::Threads>(Persistent?"down_bf16_code_persistent":name,Routes);
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, kernel, grid, dim3(Panel::Threads), 0, stream,
                            down_weights,rows,shape.hidden,shape.rows,static_cast<const uint4*>(image));
                    };
                    const auto schedule=[&]<bool Image>() {
                        if(workers<batches)launch.template operator()<Image,true>();
                        else launch.template operator()<Image,false>();
                    };
                    if(da16)schedule.template operator()<true>();
                    else schedule.template operator()<false>();
                };
                if(code_routes==128U)code.template operator()<128U>();
                else code.template operator()<CodeGate::Batch>();
                return;
            }
            if(down_panel==wide) return launch_panel.template operator()<wide>();
            if(down_panel==small) return launch_panel.template operator()<small>();
            if(da16) {
                prefill_resources<down_prefill_f16x_kq<Type,Tune,Round,true,Tile,Compact>,Threads>(name,Tune);
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16x_kq<Type,Tune,Round,true,Tile,Compact>),down_grid,dim3(Threads),0,stream,
                    down_weights,rows,shape.hidden,shape.rows,static_cast<const uint4*>(image));
                return;
            }
            prefill_resources<down_prefill_f16x_kq<Type,Tune,Round,false,Tile,Compact>,Threads>(name,Tune);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16x_kq<Type,Tune,Round,false,Tile,Compact>),down_grid,dim3(Threads),0,stream,
                down_weights,rows,shape.hidden,shape.rows,static_cast<const uint4*>(nullptr));
        };
        if(down_type==14U) {
            if(rows.route_bf16)down.template operator()<14U,false,true>("down_q6k_route_bf16");
            else if(rows.rawdots_bf16)down.template operator()<14U,true>("down_q6k_bf16");
            else down.template operator()<14U,false>("down_q6k");
        } else if(down_type==13U) {
            if(rows.route_bf16)down.template operator()<13U,false,true>("down_q5k_route_bf16");
            else if(rows.rawdots_bf16)down.template operator()<13U,true>("down_q5k_bf16");
            else down.template operator()<13U,false>("down_q5k");
        } else {
            if(rows.route_bf16)down.template operator()<12U,false,true>("down_q4k_route_bf16");
            else if(rows.rawdots_bf16)down.template operator()<12U,true>("down_q4k_bf16");
            else down.template operator()<12U,false>("down_q4k");
        }
        hip_check(hipGetLastError(),"FP16 prefill WMMA down (K-quant envelope)");
    };
    // Both stages consume one CSR layout. The legacy 64-capacity body also
    // accepts the smaller panel batches when its partner changes schedule.
    if(gate_panel==Width::legacy&&down_panel==Width::legacy&&
       moe_prompt_pass::wide_tile(count,shape.top_k,shape.experts))run.template operator()<82U>();
    else run.template operator()<80U>();
}
#endif
#if STRIX_KR_PART(0)
void enqueue_prefill(const Request& request,const PrefillRows& rows,unsigned count,unsigned clear_words,
    const unsigned char* gate,const unsigned char* up,WeightOperand down_operand,const unsigned char* down_weights,hipStream_t stream,int form,DirectBOperands direct_assets,
    const ::strix::moe_core::grouped_iu4_g64::LayerImage* w4a4) {
    const WeightOperand gate_op=resolved_gate_operand(request),up_op=resolved_up_operand(request);
    if(gate_op==WeightOperand::int4_g128||up_op==WeightOperand::int4_g128||down_operand==WeightOperand::int4_g128) {
        if(gate_op!=WeightOperand::int4_g128||up_op!=WeightOperand::int4_g128||down_operand!=WeightOperand::int4_g128||w4a4)
            throw std::invalid_argument("A8 prefill int4_g128 requires matching int4_g128 gate/up/down and no W4A4 image");
        prefill_scale_reuse_state().ran=false;
        direct_b_ran()=false;direct_b_reason()=direct_b_requested()?"format":"off";
        prefill_certificate_flag()=false;prefill_tiers_flag()=0;prefill_down_lds_flag()=false;
        prefill_fused_flag()=false;prefill_da16_flag()=false;prefill_tile64_flag()=false;prefill_small_flag()=false;prefill_clear_skipped_flag()=false;
        detail::enqueue_prefill_int4_g128(request,rows,count,clear_words,gate,up,down_weights,stream,form);
        return;
    }
    const unsigned down_type=ggml_type_of(down_operand);
    if(down_type==0U)throw std::invalid_argument("A8 prefill: unsupported down WeightOperand");
    Request resolved=request;
    if(request.gate_operand!=WeightOperand::from_ggml_type) {
        const unsigned gt=ggml_type_of(request.gate_operand);
        if(gt==0U)throw std::invalid_argument("A8 prefill: unsupported gate WeightOperand");
        resolved.gate_type=gt;
    }
    if(request.up_operand!=WeightOperand::from_ggml_type) {
        const unsigned ut=ggml_type_of(request.up_operand);
        if(ut==0U)throw std::invalid_argument("A8 prefill: unsupported up WeightOperand");
        resolved.up_type=ut;
    }
    enqueue_prefill(resolved,rows,count,clear_words,gate,up,down_type,down_weights,stream,form,direct_assets,w4a4);
}
void enqueue_prefill(const Request& request,const PrefillRows& rows,unsigned count,unsigned clear_words,
    const unsigned char* gate,const unsigned char* up,unsigned down_type,const unsigned char* down_weights,hipStream_t stream,int form,DirectBOperands direct_assets,
    const ::strix::moe_core::grouped_iu4_g64::LayerImage* w4a4) {
    if(resolved_gate_operand(request)==WeightOperand::int4_g128||resolved_up_operand(request)==WeightOperand::int4_g128)
        throw std::invalid_argument("A8 prefill int4_g128 requires the WeightOperand overload");
    if(resolved_gate_operand(request)!=operand_from_ggml_type(request.gate_type)||
       resolved_up_operand(request)!=operand_from_ggml_type(request.up_type))
        throw std::invalid_argument("A8 prefill legacy overload requires matching gate_type/up_type");
    const bool q5k=request.gate_type==13U,q20=gsq_a8::gate_type(request.gate_type);  // every GSQ gate type: dot4 form
    const bool h32=moe_core::h32::paired(request.gate_type,request.up_type,down_type);
    prefill_scale_reuse_state().ran=false;
    direct_b_ran()=false;direct_b_reason()=direct_b_requested()?"not-selected":"off";
    prefill_certificate_flag()=false;prefill_tiers_flag()=0;prefill_down_lds_flag()=false;
    prefill_fused_flag()=false;prefill_da16_flag()=false;prefill_tile64_flag()=false;prefill_small_flag()=false;prefill_clear_skipped_flag()=false;
    // The caller selected the integer W4A4 body for this layer (expert_gemm_select) and bound its image.
    if(w4a4&&w4a4->down_a4){detail::enqueue_prefill_w4a4(request,rows,count,clear_words,*w4a4,stream);return;}
    // K-quant down, top_k > 10, expert rows > 640 or a SwiGLU clamp: the K-quant envelope (plain f16x schedule).
    if(form==kquant_gate_a8_form||form==kquant_bf16_code_form||form==kquant_bf16_activation_form||form==kquant_bf16_activation_da16_form||down_type==12U||down_type==13U||down_type==14U||request.shape.top_k>max_top_k||request.shape.rows>max_rows||std::isfinite(request.swiglu_limit)) {
        detail::enqueue_prefill_kquant(request,rows,count,clear_words,gate,up,down_type,down_weights,stream,form,w4a4);
        return;
    }
    if(w4a4)throw std::invalid_argument("A8 prefill: a W4A4 gate/up-only image runs in the K-quant envelope only");
    if(rows.rawdots_bf16)
        throw std::invalid_argument("A8 prefill: BF16-rounded raw slot dots (rawdots_bf16) run in the K-quant envelope only");
    if((!h32 && ((down_type!=7U&&down_type!=8U&&!gsq_a8::down_type(down_type))||
                  (request.gate_type!=12U&&!q5k&&!q20)||(gsq_a8::down_type(down_type)&&!q20)))||
       (h32 && (form!=3 || rows.route_bf16 || rows.route_i8))||
       !gate||!up||!down_weights||
       count<16U||count%8U||count>q51_known_rows::prefill_max_rows||request.shape.top_k>max_top_k||request.shape.experts>512U||
       request.shape.hidden>max_hidden||request.shape.hidden%256U||request.shape.rows>max_rows||request.shape.rows%128U||
       request.shape.hidden%64U)
        throw std::invalid_argument("A8 prefill geometry/format is invalid");
    (void)prefill_pool_owner().rows(count);
    // qpf2k/moe-mi ROUTE bits are gated on the production Q4_K/Q5_K prefill only: with a GSQ gate type they are refused
    // (fail-closed) until that combination has its own gate. An explicit DA16 runs its GSQ form (project_quantized_prefill_f16g /
    // down_prefill_f16g DA16 trait, hip_moe_gsq_f16_prefill.inc: same halves, same bytes).
    // The resolved policy supplies provenance for ROUTE / DA16. GSQ excludes the automatic values.
    // The existing fail-closed admission also checks explicit settings.
    {
        static const unsigned defaulted=[]{const char* v=::strix::qpf2k::raw("STRIX_QPF2K_MOE_DEFAULTED");return v?static_cast<unsigned>(std::atoi(v))&3U:0U;}();
        prefill_moe_gsq_off()=q20?defaulted:0U;
    }
    if(q20&&prefill_route()!=0U)
        throw std::invalid_argument("STRIX_QPF2K_MOE_ROUTE is not qualified with the GSQ prefill profile");
    // STRIX_PREFILL_MOE_BATCH: assignments of one expert per CTA (default 8).
    static const unsigned dot4_cap=[]{const char* v=::strix::levers::raw("STRIX_PREFILL_MOE_BATCH");const int n=v?std::atoi(v):8;
        return n>=1&&n<=64?static_cast<unsigned>(n):8U;}();
    const PrefillKernelForm kernel_form=prefill_kernel_form(request,down_type,form);
    const bool f16=h32||kernel_form==PrefillKernelForm::f16_wmma;
    // H32: the production selector's batch-major choice (>= 96 assignments per expert), masked to its valid bits.
    const unsigned tune=h32?(prefill_effective_tune(request,count,down_type,form)&h32_f16_tune_mask):
        prefill_effective_tune(request,count,down_type,form);
    prefill_last_tune_value()=tune;
    if(direct_b_requested()) {
        direct_b_reason()=request.gate_type!=12U?"format":!f16?"FP16-prefill-required":
            (count!=4096U&&count!=8192U)?"prompt-shape":
            (tune!=80U&&tune!=82U&&tune!=88U)?"tune":
            prefill_core2()!=0U?"core-schedule":prefill_small()!=0U?"small-schedule":
            rows.route_bf16?"route-BF16":(!direct_assets.gate||!direct_assets.up)?"prepared-pair-unavailable":"resource-ceiling";
    }
    // Binding requests certification; the launcher supplies it only with MC on. Fail closed on every other recipe.
    const bool certificate=rows.unsafe&&form==3&&!q20&&!h32&&f16&&(tune==82U||tune==80U||tune==88U)&&prefill_route()==14U&&
        prefill_da16()&&prefill_core2()==0U&&prefill_small()==0U&&clear_words==request.shape.hidden&&
        request.shape.hidden/64U>=5U&&request.shape.rows/64U>=5U&&
        reinterpret_cast<std::uintptr_t>(rows.input.base)%16U==0U&&rows.input.stride%16U==0U;
    // GSQ experts: the GSQ FP16 down stores the BF16 slot image itself (down_prefill_f16g<..., RouteBf16>); the caller's
    // base ordered merge reads it. No I8 plane there (DA16 certificate writer only).
    const bool gsq_route=rows.route_bf16&&q20;
    if(gsq_route&&(!f16||rows.route_i8||(down_type!=gsq_a8::type_q2_0&&down_type!=gsq_a8::type_iq4_nl)||
        !rows.rawdots.base||rows.rawdots.stride%alignof(std::uint16_t)!=0U||
        rows.rawdots.stride<strix::moe_route_row_bytes(request.shape.hidden,request.shape.top_k,true)))
        throw std::invalid_argument("MoE route BF16 on GSQ experts requires the GSQ FP16 WMMA down (Q2_0 / IQ4_NL), no I8 plane");
    // Plain BF16 slot image (K-quant prompt envelope, Q5_1 down triplet; PrefillRows::route_bf16_plain): the mi DA16 down
    // writes it without the certificate sidecar, the envelope's ordered merge reads it. Its caller asked
    // kquant_prompt_q51_route_bf16_refusal on the same schedule first; this re-check fails closed.
    const bool plain_route=rows.route_bf16&&rows.route_bf16_plain&&!gsq_route;
    if(rows.route_bf16_plain&&!rows.route_bf16)
        throw std::invalid_argument("MoE plain route BF16 is a form of route BF16 (route_bf16_plain without route_bf16)");
    if(plain_route) {
        namespace qp=::strix::moe_q4k_a8::q51_prompt;
        qp::Schedule s;
        s.tune=tune;s.da16=prefill_da16();s.core2=prefill_core2();s.small=prefill_small();s.route_i8=rows.route_i8;
        s.gsq=q20;s.h32=h32;s.down_type=down_type;s.hidden=request.shape.hidden;s.intermediate=request.shape.rows;
        const char* why=!f16?"the call is not the FP16 WMMA form":rows.unsafe?"a certificate sidecar was bound":qp::route_bf16_refusal(s);
        if(why)throw std::invalid_argument(std::string("MoE plain route BF16 (K-quant prompt envelope, Q5_1 down): ")+why);
    } else if(rows.route_bf16 && !gsq_route && (!certificate || prefill_core2()!=0U || (down_type!=7U && down_type!=8U)))
        throw std::invalid_argument("MoE route BF16 requires DA16 certificate writer and matching ordered merge");
    if(rows.route_i8) {
        const auto layout=strix::moe_route_i8_layout(request.shape.hidden,request.shape.top_k);
        if(!rows.route_bf16||!strix::moe_route_i8_enabled()||layout.bytes>4U*layout.values||rows.rawdots.stride<4U*layout.values)
            throw std::invalid_argument("MoE route I8 requires enabled BF16 route and its reserved FP32 row");
        detail::prefill_route_i8_admit(tune,down_type);
        if(strix::moe_route_organizations(true,prefill_tiers()!=0,prefill_down_lds(),(prefill_tile64()&2U)!=0U).declined) {
            static const bool declined=[]{std::fprintf(stderr,"MoE route i8: tier split / down LDS epilogue / down TILE64 declined (they store BF16 route words)\n");return true;}();
            (void)declined;
        }
        static const bool witness=[]{std::fprintf(stderr,"MoE FAST lever route i8: ON (bit-changing; STRIX_PREFILL_MOE_ROUTE_I8=0 restores route bf16)\n");return true;}();
        (void)witness;
    }
    if(f16&&(request.shape.rows%128U||request.shape.hidden%256U))throw std::invalid_argument("A8 prefill FP16 WMMA geometry is invalid");
    const bool wmma=kernel_form!=PrefillKernelForm::dot4;
    const unsigned cap=f16?((tune&2U)?2U*f16_batch:f16_batch):wmma?wmma_batch:dot4_cap;
    if(f16) {
        if(request.input!=InputKind::bf16)throw std::invalid_argument("A8 prefill FP16 WMMA requires BF16 input rows");
        hip_check(hipPeekAtLastError(),"FP16 prefill prologue stale error");
        // qpf2k/moe-mi STRIX_QPF2K_MOE_ROUTE bit 2 (hip_moe_prefill_route.inc): same words, one read of each row, one barrier.
        const auto aligned16=[](const void* p,std::size_t stride){return reinterpret_cast<std::uintptr_t>(p)%16U==0U&&stride%16U==0U;};
        // ROUTE bit 8 (hip_moe_prefill_route.inc): the accumulation view is not zeroed here; the caller's merge
        // (known_moe_prefill_merge_kernel_z) writes the same zeros on its skip paths (clear_words == hidden: the same words).
        const bool skip_clear=!h32&&(prefill_route()&8U)!=0U&&(prefill_core2()&512U)==0U&&clear_words==request.shape.hidden;
        if(skip_clear){prefill_clear_skipped_flag()=true;
            static const bool witness=[]{std::fprintf(stderr,"qpf2k-moe-mi route clear moved to the merge\n");return true;}();(void)witness;}
        const unsigned prologue_clear=skip_clear?0U:clear_words;
        if(!h32&&(prefill_route()&2U)&&request.shape.hidden%8U==0U&&request.shape.hidden<=max_hidden&&request.shape.top_k<=32U&&
            aligned16(rows.input.base,rows.input.stride)) {
            static const bool witness=[]{std::fprintf(stderr,"qpf2k-moe-mi route prologue v2 active\n");return true;}();(void)witness;
            if(certificate)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, f16_prefill_prologue_v2_certificate,dim3(count),dim3(256),0,stream,rows,request.shape.hidden,request.shape.top_k,
                request.shape.experts,prologue_clear,(tune&16U)?f16_prefill_a16():nullptr,
                aligned16(rows.clear.base,rows.clear.stride)&&clear_words%4U==0U?1U:0U);
            else
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, f16_prefill_prologue_v2,dim3(count),dim3(256),0,stream,rows,request.shape.hidden,request.shape.top_k,
                request.shape.experts,prologue_clear,(tune&16U)?f16_prefill_a16():nullptr,
                aligned16(rows.clear.base,rows.clear.stride)&&clear_words%4U==0U?1U:0U);
        } else
        if(h32)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(f16_prefill_prologue<true>),dim3(count),dim3(256),0,stream,rows,request.shape.hidden,
            request.shape.top_k,request.shape.experts,prologue_clear,(tune&16U)?f16_prefill_a16():nullptr);
        else
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(f16_prefill_prologue<false>),dim3(count),dim3(256),0,stream,rows,request.shape.hidden,request.shape.top_k,
            request.shape.experts,prologue_clear,(tune&16U)?f16_prefill_a16():nullptr);
        hip_check(hipGetLastError(),"FP16 prefill prologue");
    } else enqueue_prefill_prologue(request,rows,count,clear_words,stream);
    const unsigned assignments=count*request.shape.top_k;
    // Form 2 retains its historical test admission bound; every admitted form now uses the shared CSR.
    if(form==2&&count>2048U)throw std::invalid_argument("A8 prefill serial CSR builder admits at most 2048 rows");
    const unsigned blocks=PrefillCsrPlan::blocks_for(count,request.shape.top_k);
    if(blocks==0U||blocks>csr_mw_blocks_max())throw std::invalid_argument("qpf2k CSR multi-CTA block count out of range");
    // RoutePrune (FAST, default off): zero the negligible route weights, then plan the kept assignments only.
    const auto prune=h32?::strix::moe_core::RoutePrune{}:prefill_route_prune_state();
    if(prune.active()) {
        static const bool witness=[]{std::fprintf(stderr,"qpf2k-moe route prune active\n");return true;}();
        (void)witness;
        hip_check(::strix::moe_core::enqueue_route_prune(const_cast<float*>(rows.route_weights.base),rows.route_weights.stride,count,
            request.shape.top_k,prune,stream),"MoE route prune");
    }
    detail::enqueue_prefill_csr(rows,count,request.shape.experts,request.shape.top_k,cap,stream,certificate,prune.active(),"A8 prefill CSR");
    prefill_stage_reached(1U,stream);
    // STRIX_PREFILL_MOE_CSR_DUMP=1 (diagnostic, synchronizes): rows-per-expert histogram of each call.
    static const bool csr_dump=strix::envcfg::flag("STRIX_PREFILL_MOE_CSR_DUMP", false);
    if(csr_dump) {
        std::vector<unsigned> offsets(request.shape.experts+1U);
        hip_check(hipMemcpyAsync(offsets.data(),rows.csr.offsets,4U*offsets.size(),hipMemcpyDeviceToHost,stream),"CSR dump");
        hip_check(hipStreamSynchronize(stream),"CSR dump");
        std::array<unsigned,8> bucket{};unsigned largest=0;
        for(unsigned e=0;e<request.shape.experts;++e) {
            const unsigned n=offsets[e+1U]-offsets[e];largest=std::max(largest,n);
            bucket[n==0U?0U:n<=16U?1U:n<=32U?2U:n<=64U?3U:n<=128U?4U:n<=256U?5U:n<=512U?6U:7U]++;
        }
        std::fprintf(stderr,"moe-csr T=%u experts n=0:%u 1-16:%u 17-32:%u 33-64:%u 65-128:%u 129-256:%u 257-512:%u >512:%u max %u\n",
            count,bucket[0],bucket[1],bucket[2],bucket[3],bucket[4],bucket[5],bucket[6],bucket[7],largest);
        // Batch fill at both caps (64/128 rows): batches, partial batches, their rows, padded tile rows; partial < 32 rows too.
        for(const unsigned c:{64U,128U}) {
            unsigned long long b=0,partial=0,partial_rows=0,pad=0,small=0,small_rows=0;
            for(unsigned e=0;e<request.shape.experts;++e) {
                const unsigned n=offsets[e+1U]-offsets[e];if(!n)continue;
                b+=(n+c-1U)/c;
                if(const unsigned r=n%c) {++partial;partial_rows+=r;pad+=c-r;if(r<32U){++small;small_rows+=r;}}
            }
            std::fprintf(stderr,"moe-csr-fill T=%u cap %u assignments %u batches %llu partial %llu partial_rows %llu pad_rows %llu fill %.4f small32 %llu small32_rows %llu\n",
                count,c,offsets[request.shape.experts],b,partial,partial_rows,pad,b?static_cast<double>(offsets[request.shape.experts])/static_cast<double>(b*c):0.0,small,small_rows);
        }
    }
    const unsigned batches=std::min(assignments,request.shape.experts+(assignments+cap-1U)/cap);
    // The six mutually exclusive tails; each launches its own kernel families.
    const detail::PrefillTail kr_tail{request,rows,count,gate,up,down_type,down_weights,stream,form,direct_assets,q5k,q20,tune,cap,
        assignments,batches,certificate,gsq_route,wmma};
    if(h32){detail::prefill_tail_h32(kr_tail);return;}
    if(f16&&q20){detail::prefill_tail_gsq_f16(kr_tail);return;}
    if(f16) {
        if(detail::prefill_f16_production_tune(tune))detail::prefill_tail_f16_production(kr_tail);
        else detail::prefill_tail_f16_tunes(kr_tail);
        return;
    }
    detail::prefill_tail_int(kr_tail);
}
// The FP16 prologue and the shared CSR plan of the prompt rows: one instantiation, launched for every part from here.
void detail::launch_f16_prefill_prologue(const PrefillRows& rows,unsigned count,unsigned hidden,unsigned top_k,unsigned experts,
    unsigned clear_words,uint4* a16,hipStream_t stream) {
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(f16_prefill_prologue<false>),dim3(count),dim3(256),0,stream,rows,hidden,top_k,
        experts,clear_words,a16);
}
void detail::enqueue_prefill_csr(const PrefillRows& rows,unsigned count,unsigned experts,unsigned top_k,unsigned cap,hipStream_t stream,
    bool certificate,bool pruned,const char* what) {
    hip_check(PrefillCsrPlan::enqueue(rows,count,experts,top_k,cap,csr_mw_scratch(),stream,certificate,pruned),what);
}
// The iu8 WMMA gate / up of the prompt tail (prefill_tail_int, part 1), 16 waves per CTA: its two instantiations sit with
// the decode window's (enqueue_window), which run the same gate_up_chains bodies on their own LDS stage.
void detail::launch_prefill_wmma_gate_up(bool q5k,dim3 grid,hipStream_t stream,const unsigned char* gate,const unsigned char* up,
    const PrefillRows& rows,unsigned hidden,unsigned outputs) {
    constexpr unsigned project_waves=16U;
    if(q5k)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_wmma<true,project_waves>),grid,dim3(32U*project_waves),0,stream,
        gate,up,rows,hidden,outputs,0.0F);
    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_wmma<false,project_waves>),grid,dim3(32U*project_waves),0,stream,
        gate,up,rows,hidden,outputs,0.0F);
}
#endif
#if STRIX_KR_PART(1)
void detail::prefill_tail_int(const PrefillTail& kr_tail) {
    STRIX_KR_PREFILL_TAIL_LOCALS(kr_tail)
    if(wmma) {
        // 16 waves per CTA (measured best against 8; down also against 4).
        constexpr unsigned project_waves=16U,down_waves=16U;
        if(q20) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_wmma_q20<project_waves>),dim3(batches,request.shape.rows/(8U*project_waves)),
                dim3(32U*project_waves),0,stream,gate,up,rows,request.shape.hidden,request.shape.rows);
            hip_check(hipGetLastError(),"A8 prefill WMMA Q2_0 gate/up projection");
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_wmma_q20<down_waves>),dim3(batches,request.shape.hidden/(16U*down_waves)),
                dim3(32U*down_waves),0,stream,down_weights,rows,request.shape.hidden,request.shape.rows);
            hip_check(hipGetLastError(),"A8 prefill WMMA Q2_0 down");
            return;
        }
        const dim3 project_grid(batches,request.shape.rows/(8U*project_waves));
        detail::launch_prefill_wmma_gate_up(q5k,project_grid,stream,gate,up,rows,request.shape.hidden,request.shape.rows);
        hip_check(hipGetLastError(),"A8 prefill WMMA gate/up projection");
        const dim3 down_grid(batches,request.shape.hidden/(16U*down_waves));
        if(down_type==7U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_wmma<true,down_waves>),down_grid,dim3(32U*down_waves),0,
            stream,down_weights,rows,request.shape.hidden,request.shape.rows);
        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_wmma<false,down_waves>),down_grid,dim3(32U*down_waves),0,
            stream,down_weights,rows,request.shape.hidden,request.shape.rows);
        hip_check(hipGetLastError(),"A8 prefill WMMA integer down");
        return;
    }
    const dim3 project_grid(batches,request.shape.rows/32U);
    if(q20) {
        const auto iq_project=[&]<std::uint32_t T>(){STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_iq<T,4U>),project_grid,dim3(256),0,
            stream,gate,up,rows,request.shape.hidden,request.shape.rows);};
        if(request.gate_type==gsq_a8::type_iq2_s)iq_project.template operator()<gsq_a8::type_iq2_s>();
        else if(request.gate_type==gsq_a8::type_iq3_xxs)iq_project.template operator()<gsq_a8::type_iq3_xxs>();
        else if(request.gate_type==gsq_a8::type_iq3_s)iq_project.template operator()<gsq_a8::type_iq3_s>();
        else if(request.gate_type==gsq_a8::type_iq4_xs)iq_project.template operator()<gsq_a8::type_iq4_xs>();
        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_q20<4U>),project_grid,dim3(256),0,stream,gate,up,rows,
            request.shape.hidden,request.shape.rows);
        hip_check(hipGetLastError(),"A8 prefill GSQ gate/up projection");
        if(down_type==gsq_a8::type_iq4_nl)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_iq<gsq_a8::type_iq4_nl,8U>),
            dim3(batches,request.shape.hidden/64U),dim3(256),0,stream,down_weights,rows,request.shape.hidden,request.shape.rows);
        else if(down_type==42U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_q20<8U>),dim3(batches,request.shape.hidden/64U),dim3(256),0,
            stream,down_weights,rows,request.shape.hidden,request.shape.rows);
        else if(down_type==7U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill<8U,true>),dim3(batches,request.shape.hidden/64U),dim3(256),0,
            stream,down_weights,rows,request.shape.hidden,request.shape.rows);
        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill<8U,false>),dim3(batches,request.shape.hidden/64U),dim3(256),0,
            stream,down_weights,rows,request.shape.hidden,request.shape.rows);
        hip_check(hipGetLastError(),"A8 prefill Q2_0 integer down");
        return;
    }
    if(q5k)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill<4U,true>),project_grid,dim3(256),0,stream,gate,up,rows,
        request.shape.hidden,request.shape.rows);
    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill<4U,false>),project_grid,dim3(256),0,stream,gate,up,rows,
        request.shape.hidden,request.shape.rows);
    hip_check(hipGetLastError(),"A8 prefill gate/up projection");
    const dim3 down_grid(batches,request.shape.hidden/64U);
    if(down_type==7U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill<8U,true>),down_grid,dim3(256),0,stream,down_weights,rows,
        request.shape.hidden,request.shape.rows);
    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill<8U,false>),down_grid,dim3(256),0,stream,down_weights,rows,
        request.shape.hidden,request.shape.rows);
    hip_check(hipGetLastError(),"A8 prefill integer down");
}
void detail::enqueue_prefill_int4_g128(const Request& request,const PrefillRows& rows,unsigned count,unsigned clear_words,
    const unsigned char* gate,const unsigned char* up,const unsigned char* down_weights,hipStream_t stream,int form) {
    const auto& shape=request.shape;
    const bool clamp=std::isfinite(request.swiglu_limit);
    if(!gate||!up||!down_weights||
       !int4_g128_prefill_supported(shape.hidden,shape.rows,shape.experts,shape.top_k,count)||
       (request.input!=InputKind::bf16&&request.input!=InputKind::fp32)||
       std::isnan(request.swiglu_limit)||(clamp&&!(request.swiglu_limit>0.0F))||clear_words>shape.hidden)
        throw std::invalid_argument("A8 prefill int4_g128 geometry or arguments invalid");
    if(form!=-1&&form!=0&&form!=1&&form!=int4_g128_a8_prefill_form)
        throw std::invalid_argument("A8 prefill int4_g128 supports form -1, 0 (dot4), 1 or 71 (iu8 WMMA) only");
    if(rows.route_i8||rows.code_activation_bf16||rows.route_bf16_plain||rows.unsafe||prefill_route_prune_state().active())
        throw std::invalid_argument("A8 prefill int4_g128 rejects route_i8, code_activation_bf16, route_bf16_plain, unsafe and route_prune");
    if(rows.route_bf16&&(!rows.rawdots.base||rows.rawdots.stride%alignof(float)!=0U||
        rows.rawdots.stride<strix::moe_route_row_bytes(shape.hidden,shape.top_k,true)))
        throw std::invalid_argument("A8 prefill int4_g128: invalid BF16 slot image");
    (void)prefill_pool_owner().rows(count);
    enqueue_prefill_prologue(request,rows,count,clear_words,stream,true);
    const unsigned assignments=count*shape.top_k;
    const unsigned blocks=PrefillCsrPlan::blocks_for(count,shape.top_k);
    if(blocks==0U||blocks>csr_mw_blocks_max())
        throw std::invalid_argument("A8 prefill int4_g128 CSR multi-CTA block count out of range");
    const bool use_wmma=(form!=0);
    // STRIX_PREFILL_INT4_G128_WMMA_BATCH: 64 (default ON, 0-ULP bit-exact 64-row K-tiled LDS stage / 64-row CSR batch),
    // 32 (32-row LDS stage), or 16 (incumbent rollback).
    static const unsigned int4_wmma_cap=[]{
        const unsigned v=strix::envcfg::number<unsigned>("STRIX_PREFILL_INT4_G128_WMMA_BATCH",64U,16U,64U);
        if(v!=16U&&v!=32U&&v!=64U)
            throw std::invalid_argument("STRIX_PREFILL_INT4_G128_WMMA_BATCH must be 16, 32 or 64");
        return v;
    }();
    // STRIX_PREFILL_INT4_G128_STAGE64: 1 (default ON: K-tiled 64-row stage64<24> with 1.0x weight reads),
    // 0 (rollback to 32-row stage32<16> with 2x weight reads for batches > 32).
    static const bool int4_wmma_stage64=strix::envcfg::flag("STRIX_PREFILL_INT4_G128_STAGE64",true,strix::EnvFlagMatch::exact);
    const unsigned cap=use_wmma?int4_wmma_cap:8U;
    detail::enqueue_prefill_csr(rows,count,shape.experts,shape.top_k,cap,stream,false,false,"A8 prefill CSR (int4_g128)");
    prefill_stage_reached(1U,stream);
    const unsigned batches=std::min(assignments,shape.experts+(assignments+cap-1U)/cap);
    if(use_wmma) {
        if(cap>2U*wmma_batch&&cap<=4U*wmma_batch&&int4_wmma_stage64&&shape.hidden%256U==0U) {
            constexpr unsigned Waves=16U;
            const dim3 project_grid(shape.rows/(8U*Waves),batches);
            const dim3 down_grid(shape.hidden/(16U*Waves),batches);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_prefill_wmma_int4_g128_stage64<Waves>),
                project_grid,dim3(32U*Waves),0,stream,gate,up,rows,shape.hidden,shape.rows,request.swiglu_limit);
            hip_check(hipGetLastError(),"A8 prefill WMMA int4_g128 stage64 gate/up");
            prefill_stage_reached(2U,stream);
            const auto launch_down=[&]<bool Round,bool Compact=false>() {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_wmma_int4_g128_stage64<Waves,Round,Compact>),
                    down_grid,dim3(32U*Waves),0,stream,down_weights,rows,shape.hidden,shape.rows);
            };
            if(rows.route_bf16) launch_down.template operator()<false,true>();
            else if(rows.rawdots_bf16) launch_down.template operator()<true>();
            else launch_down.template operator()<false>();
            hip_check(hipGetLastError(),"A8 prefill WMMA int4_g128 stage64 down");
        } else if(cap>wmma_batch&&shape.hidden<=c1_max_rows&&shape.hidden%256U==0U) {
            constexpr unsigned Waves=16U;
            const dim3 project_grid(shape.rows/(8U*Waves),batches);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_prefill_wmma_int4_g128_stage32<Waves>),
                project_grid,dim3(32U*Waves),0,stream,gate,up,rows,shape.hidden,shape.rows,request.swiglu_limit);
            hip_check(hipGetLastError(),"A8 prefill WMMA int4_g128 stage32 gate/up");
            prefill_stage_reached(2U,stream);
            const dim3 down_grid(shape.hidden/(16U*Waves),batches);
            const auto launch_down=[&]<bool Round,bool Compact=false>() {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_wmma_int4_g128_stage32<Waves,Round,Compact>),
                    down_grid,dim3(32U*Waves),0,stream,down_weights,rows,shape.hidden,shape.rows);
            };
            if(rows.route_bf16) launch_down.template operator()<false,true>();
            else if(rows.rawdots_bf16) launch_down.template operator()<true>();
            else launch_down.template operator()<false>();
            hip_check(hipGetLastError(),"A8 prefill WMMA int4_g128 stage32 down");
        } else if(cap>wmma_batch) {
            constexpr unsigned Waves=8U;
            const dim3 project_grid(batches,shape.rows/(8U*Waves));
            if(shape.hidden<=c1_max_rows)
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_prefill_wmma_int4_g128_loop16<Waves,c1_max_rows/32U>),
                    project_grid,dim3(32U*Waves),0,stream,gate,up,rows,shape.hidden,shape.rows,request.swiglu_limit);
            else
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_prefill_wmma_int4_g128_loop16<Waves,max_hidden/32U>),
                    project_grid,dim3(32U*Waves),0,stream,gate,up,rows,shape.hidden,shape.rows,request.swiglu_limit);
            hip_check(hipGetLastError(),"A8 prefill WMMA int4_g128 loop16 gate/up");
            prefill_stage_reached(2U,stream);
            const dim3 down_grid(batches,shape.hidden/(16U*Waves));
            const auto launch_down=[&]<bool Round,bool Compact=false>() {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_wmma_int4_g128_loop16<Waves,Round,Compact>),
                    down_grid,dim3(32U*Waves),0,stream,down_weights,rows,shape.hidden,shape.rows);
            };
            if(rows.route_bf16) launch_down.template operator()<false,true>();
            else if(rows.rawdots_bf16) launch_down.template operator()<true>();
            else launch_down.template operator()<false>();
            hip_check(hipGetLastError(),"A8 prefill WMMA int4_g128 loop16 down");
        } else {
            constexpr unsigned Waves=8U;
            const dim3 project_grid(batches,shape.rows/(8U*Waves));
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_prefill_wmma_int4_g128<Waves>),
                project_grid,dim3(32U*Waves),0,stream,gate,up,rows,shape.hidden,shape.rows,request.swiglu_limit);
            hip_check(hipGetLastError(),"A8 prefill WMMA int4_g128 gate/up");
            prefill_stage_reached(2U,stream);
            const dim3 down_grid(batches,shape.hidden/(16U*Waves));
            const auto launch_down=[&]<bool Round,bool Compact=false>() {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_wmma_int4_g128<Waves,Round,Compact>),
                    down_grid,dim3(32U*Waves),0,stream,down_weights,rows,shape.hidden,shape.rows);
            };
            if(rows.route_bf16) launch_down.template operator()<false,true>();
            else if(rows.rawdots_bf16) launch_down.template operator()<true>();
            else launch_down.template operator()<false>();
            hip_check(hipGetLastError(),"A8 prefill WMMA int4_g128 down");
        }
    } else {
        const dim3 project_grid(batches,shape.rows/32U);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_prefill_dot4_int4_g128<4U>),
            project_grid,dim3(256),0,stream,gate,up,rows,shape.hidden,shape.rows,request.swiglu_limit);
        hip_check(hipGetLastError(),"A8 prefill dot4 int4_g128 gate/up");
        prefill_stage_reached(2U,stream);
        const dim3 down_grid(batches,shape.hidden/32U);
        const auto launch_down=[&]<bool Round,bool Compact=false>() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_dot4_int4_g128<4U,Round,Compact>),
                down_grid,dim3(256),0,stream,down_weights,rows,shape.hidden,shape.rows);
        };
        if(rows.route_bf16) launch_down.template operator()<false,true>();
        else if(rows.rawdots_bf16) launch_down.template operator()<true>();
        else launch_down.template operator()<false>();
        hip_check(hipGetLastError(),"A8 prefill dot4 int4_g128 down");
    }
}
#endif
#if STRIX_KR_PART(3)
// One pass of prompt rows from a bound rot-lut pack (moe_core/hip_moe_rot_lut_f16_prefill.inc; plan:
// strix/moe_rot_lut_prompt_plan.hpp): the FP16 prologue and the shared CSR, the rotated FP16 image of the rows, gate/up,
// the rotated FP16 image of every slot's activation, down. The caller merges the raw slot dots as for every tile form.
void detail::enqueue_prefill_rot_lut(const Request& request,const PrefillRows& rows,unsigned count,unsigned clear_words,
    const RotLutPromptBanks& banks,hipStream_t stream) {
    namespace plan=::strix::moe_rot_lut_prompt;
    const auto& shape=request.shape;
    const plan::Geometry g{shape.hidden,shape.rows,shape.experts,shape.top_k};
    if(plan::refusal(g,banks.gate.bits,banks.up.bits,banks.down.bits)||!plan::rows_admitted(count)||
       count>q51_known_rows::prefill_max_rows||rows.route_i8||rows.rawdots_bf16||rows.code_activation_bf16||rows.unsafe)
        throw std::invalid_argument("rot-lut prompt rows: geometry, banks or row views outside the contract");
    for(const auto* bank:{&banks.gate,&banks.up,&banks.down})
        if(!bank->tiles||!bank->row_scale||!bank->tables)throw std::invalid_argument("rot-lut prompt rows: a bank is not resident");
    (void)prefill_pool_owner().rows(count);
    hip_check(hipPeekAtLastError(),"rot-lut prompt prologue stale error");
    detail::launch_f16_prefill_prologue(rows,count,shape.hidden,shape.top_k,shape.experts,clear_words,static_cast<uint4*>(nullptr),stream);
    hip_check(hipGetLastError(),"rot-lut prompt prologue");
    const unsigned blocks=PrefillCsrPlan::blocks_for(count,shape.top_k);
    if(blocks==0U||blocks>csr_mw_blocks_max())
        throw std::invalid_argument("rot-lut prompt rows: CSR multi-CTA block count out of range");
    const auto pass=plan::pass(g,count);
    detail::enqueue_prefill_csr(rows,count,shape.experts,shape.top_k,pass.cap,stream,false,false,"rot-lut prompt CSR");
    prefill_stage_reached(1U,stream);
    uint4* a16=f16_prefill_a16();
    const auto bank=[](const RotLutPromptBank& b){return RotLutF16Bank{b.tiles,b.row_scale,b.tables};};
    const auto grid=[](const plan::Grid& x){return dim3(x.x,x.y);};
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rot_lut_f16_rotate_hidden,grid(pass.rotate_hidden),dim3(pass.rotate_hidden.threads),0,stream,
        rows,a16,shape.hidden);
    hip_check(hipGetLastError(),"rot-lut prompt hidden rotation");
    const auto launch=[&]<unsigned Tune>() {
        constexpr unsigned Threads=F16Tile<Tune>::Threads;
        const auto gate_up=[&]<unsigned Bits>() {
            prefill_resources<project_quantized_prefill_f16r<Bits,Tune>,Threads>("gate_up_rot_lut",Tune+1000U*Bits);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16r<Bits,Tune>),grid(pass.gate_up),dim3(Threads),0,
                stream,bank(banks.gate),bank(banks.up),rows,shape.hidden,shape.rows,static_cast<const uint4*>(a16));
        };
        if(banks.gate.bits==4U)gate_up.template operator()<4U>();
        else gate_up.template operator()<6U>();
        hip_check(hipGetLastError(),"rot-lut prompt gate/up");
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, rot_lut_f16_rotate_slots,grid(pass.rotate_slots),dim3(pass.rotate_slots.threads),0,stream,
            rows,shape.rows);
        hip_check(hipGetLastError(),"rot-lut prompt slot rotation");
        prefill_stage_reached(2U,stream);
        const auto down=[&]<unsigned Bits,bool RouteBf16>() {
            prefill_resources<down_prefill_f16r<Bits,Tune,RouteBf16>,Threads>(RouteBf16?"down_rot_lut_route_bf16":"down_rot_lut",
                Tune+1000U*Bits);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16r<Bits,Tune,RouteBf16>),grid(pass.down),dim3(Threads),0,
                stream,bank(banks.down),rows,shape.hidden,shape.rows);
        };
        if(banks.down.bits==4U){if(rows.route_bf16)down.template operator()<4U,true>();else down.template operator()<4U,false>();}
        else{if(rows.route_bf16)down.template operator()<6U,true>();else down.template operator()<6U,false>();}
        hip_check(hipGetLastError(),"rot-lut prompt down");
    };
    if(pass.gate_up.threads!=F16Tile<16U>::Threads&&pass.gate_up.threads!=F16Tile<18U>::Threads)
        throw std::logic_error("rot-lut prompt rows: the plan's tile is not instantiated");
    if(pass.tune==18U)launch.template operator()<18U>();
    else launch.template operator()<16U>();
}
void detail::prefill_tail_h32(const PrefillTail& kr_tail) {
    STRIX_KR_PREFILL_TAIL_LOCALS(kr_tail)
        const auto launch=[&]<unsigned Tune>() {
            using Tile=F16Tile<Tune>;
            constexpr auto Type=moe_core::h32::gguf_type;
            constexpr unsigned Threads=Tile::Threads,Outs=Tile::Columns/2U;
            prefill_resources<project_quantized_prefill_f16g<Type,Tune>,Threads>("gate_up_h32",Tune);
            // Tune bit 16: gate/up stages the prologue's H32 A16 image (f16_prefill_prologue<true>); the down has no A
            // image (it rotates the FP32 h words), so it runs the same kernel for 16 / 0 (bit 2 only).
            constexpr unsigned DownTune=Tune&2U;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16g<Type,Tune>),
                dim3(request.shape.rows/Outs,batches),dim3(Threads),0,stream,gate,up,rows,request.shape.hidden,request.shape.rows,
                (Tune&16U)?f16_prefill_a16():nullptr);
            hip_check(hipGetLastError(),"H32 IQ4_NL FP16 prefill gate/up");
            prefill_resources<down_prefill_f16g<Type,DownTune>,Threads>("down_h32",DownTune);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16g<Type,DownTune>),
                dim3(request.shape.hidden/Tile::Columns,batches),dim3(Threads),0,stream,down_weights,rows,request.shape.hidden,request.shape.rows);
            hip_check(hipGetLastError(),"H32 IQ4_NL FP16 prefill down");
        };
        if(tune==18U)launch.template operator()<18U>();
        else if(tune==16U)launch.template operator()<16U>();
        else if(tune&2U)launch.template operator()<2U>();
        else launch.template operator()<0U>();
        return;
}
void detail::prefill_tail_gsq_f16(const PrefillTail& kr_tail) {
    STRIX_KR_PREFILL_TAIL_LOCALS(kr_tail)
        // GSQ FP16 kernels: tune bits 1 and 4 and the diagnostic bits (the other bits are layout/dequantization
        // forms of the production kernels with the same bytes).
        const unsigned gtune=tune&gsq_f16_tune_mask;
        // DA16 (GSQ form, explicit STRIX_QPF2K_MOE_DA16=1 / set_prefill_da16(1)): the shared image and batch counters
        // (reserve_prefill_pools); without room the base down runs (witness). Diagnostic tunes keep the base form.
        const std::uint64_t image_halves=static_cast<std::uint64_t>(assignments)*request.shape.rows;
        const bool want_da16=prefill_da16()&&(gtune&(256U|512U|1024U))==0U;
        const bool da16=want_da16&&da16_image_width()>=request.shape.rows&&image_halves*2U<=da16_image_bytes()&&
            batches<=da16_counter_words()&&request.shape.rows%8U==0U;
        if(want_da16&&!da16) {
            static const bool witness=[]{std::fprintf(stderr,"qpf2k MoE GSQ FP16 prefill: DA16 image not reserved for this shape: "
                "base down\n");return true;}();
            (void)witness;
        }
        unsigned* arrive=nullptr;uint4* image=nullptr;
        if(da16) {
            prefill_da16_flag()=true;
            arrive=da16_counters();image=da16_image();
            hip_check(hipMemsetAsync(arrive,0,static_cast<std::size_t>(batches)*sizeof(unsigned),stream),"GSQ FP16 prefill DA16 counters clear");
        }
        const auto launch=[&]<unsigned Tune>() {
            using Tile=F16Tile<Tune>;
            constexpr unsigned Threads=Tile::Threads,Outs=Tile::Columns/2U;
            const uint4* a16=(Tune&16U)?f16_prefill_a16():nullptr;
            const auto gate_up_as=[&]<std::uint32_t G,bool DA16>() {
                prefill_resources<project_quantized_prefill_f16g<G,Tune,DA16>,Threads>(DA16?"gate_up_gsq_da16":"gate_up_gsq",Tune);
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16g<G,Tune,DA16>),dim3(request.shape.rows/Outs,batches),dim3(Threads),0,
                    stream,gate,up,rows,request.shape.hidden,request.shape.rows,a16,arrive,image);
            };
            const auto gate_up=[&]<std::uint32_t G>() {
                if constexpr(gsq_f16_da16_tune<Tune>) if(da16) return gate_up_as.template operator()<G,true>();
                gate_up_as.template operator()<G,false>();
            };
            const auto down_as=[&]<std::uint32_t D,bool RouteBf16,bool DA16>(const char* name) {
                prefill_resources<down_prefill_f16g<D,Tune,RouteBf16,DA16>,Threads>(name,Tune);
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16g<D,Tune,RouteBf16,DA16>),dim3(request.shape.hidden/Tile::Columns,batches),dim3(Threads),0,
                    stream,down_weights,rows,request.shape.hidden,request.shape.rows,static_cast<const uint4*>(image));
            };
            const auto down=[&]<std::uint32_t D>() {
                if constexpr(gsq_f16_da16_tune<Tune>) if(da16) {
                    if(gsq_route)down_as.template operator()<D,true,true>("down_gsq_route_bf16_da16");
                    else down_as.template operator()<D,false,true>("down_gsq_da16");
                    return;
                }
                if(gsq_route)down_as.template operator()<D,true,false>("down_gsq_route_bf16");
                else down_as.template operator()<D,false,false>("down_gsq");
            };
            switch(request.gate_type) {
            case gsq_a8::type_q2_0: gate_up.template operator()<gsq_a8::type_q2_0>(); break;
            case gsq_a8::type_iq2_s: gate_up.template operator()<gsq_a8::type_iq2_s>(); break;
            case gsq_a8::type_iq3_xxs: gate_up.template operator()<gsq_a8::type_iq3_xxs>(); break;
            case gsq_a8::type_iq3_s: gate_up.template operator()<gsq_a8::type_iq3_s>(); break;
            default: gate_up.template operator()<gsq_a8::type_iq4_xs>(); break;
            }
            hip_check(hipGetLastError(),"GSQ FP16 prefill gate/up projection");
            if(down_type==gsq_a8::type_q2_0)down.template operator()<gsq_a8::type_q2_0>();
            else down.template operator()<gsq_a8::type_iq4_nl>();
            hip_check(hipGetLastError(),"GSQ FP16 prefill down");
        };
        const bool launched=[&]<unsigned... T>(std::integer_sequence<unsigned,T...>){
            return ((gtune==T&&(launch.template operator()<T>(),true))||...);
        }(std::integer_sequence<unsigned,0U,2U,16U,18U,272U,274U,528U,530U,1040U,1042U>{});
        if(!launched)throw std::invalid_argument("GSQ FP16 prefill tune is not instantiated");
        return;
}
#endif
#if STRIX_KR_PART(3) || STRIX_KR_PART(4)
// The FP16 schedule of one tune (the tails below select it): parts 3 and 4 instantiate disjoint tune sets.
namespace {
        // Forms 4..18 expose each schedule to byte-comparison fixtures. Form 3 uses
        // the opt-in environment selector; no arithmetic/profile identity changes.
template<unsigned Tune> void prefill_f16_launch(const detail::PrefillTail& kr_tail) {
    STRIX_KR_PREFILL_TAIL_LOCALS(kr_tail)
            if constexpr((Tune&~9U)!=0U) {
                // Redone tiles (bits 1, 2, 4): grid x = output tile (the tiles of a batch run together), y = batch.
                using Tile=F16Tile<Tune>;
                constexpr unsigned Threads=Tile::Threads,Outs=Tile::Columns/2U;
                if(q5k)prefill_resources<project_quantized_prefill_f16x<true,Tune>,Threads>("gate_up_q5k",Tune);
                else prefill_resources<project_quantized_prefill_f16x<false,Tune>,Threads>("gate_up_q4k",Tune);
                if(down_type==7U)prefill_resources<down_prefill_f16x<true,Tune>,Threads>("down_q51",Tune);
                else prefill_resources<down_prefill_f16x<false,Tune>,Threads>("down_q80",Tune);
                const uint4* a16=(Tune&16U)?f16_prefill_a16():nullptr;
                const dim3 project_grid(request.shape.rows/Outs,batches);
                bool direct=direct_b_requested()&&direct_assets.gate&&direct_assets.up&&!q5k&&
                    (count==4096U||count==8192U)&&prefill_core2()==0U&&prefill_small()==0U&&!rows.route_bf16;
                if constexpr(Tune==80U||Tune==82U||Tune==88U) {
                    if(direct)direct=prefill_da16()?direct_b_resource_admitted<Tune,true>():direct_b_resource_admitted<Tune,false>();
                } else direct=false;
                const auto direct_project=[&]<bool DA16>(unsigned* arrive,uint4* image) {
                    using DT=DirectBTile<Tune>;
                    prefill_resources_at(reinterpret_cast<const void*>(direct_b_kernel<Tune,DA16>()),"gate_up_q4k_direct_b",Tune,DT::Threads);
                    launch_prefill_direct_b<Tune,DA16>(dim3(request.shape.rows/DT::Outputs,batches),stream,
                        direct_assets.gate,direct_assets.up,rows,request.shape.hidden,request.shape.rows,a16,arrive,image);
                    direct_b_ran()=true;direct_b_reason()="engaged";
                };
                // qpf2k core2 (STRIX_QPF2K_MOE = 1, 3, 5 or 7; production tunes 80 and 82 only): same bits.
                // The depth-D pipeline primes D stages: K steps (hidden/64 for gate/up, rows/64 for down) must be >= 5.
                if constexpr(Tune==80U||Tune==82U) if(const unsigned core=request.shape.hidden/64U>=5U&&request.shape.rows/64U>=5U?prefill_core2():0U) {
                    if(core==257U) {
                        // qpf2k P1 (hip_moe_prefill_p1.inc, design-5.md): gate/up and down in one ordered-claim launch; same bits.
                        const unsigned lag=p1_lag();
                        static bool seen=false;
                        if(!seen){seen=true;std::fprintf(stderr,"qpf2k-moe p1 active tune=%u core=257 lag=%u\n",Tune,lag);}
                        const unsigned G=request.shape.rows/Outs,Dn=request.shape.hidden/Tile::Columns;
                        if(batches>p1_max_batches()||p1_pool_words()%2U)throw std::invalid_argument("qpf2k P1 batch counters exceed the pool");
                        unsigned* pool=p1_counter_pool();
                        hip_check(hipMemsetAsync(pool,0,(2U+static_cast<std::size_t>(batches))*sizeof(unsigned),stream),"qpf2k P1 counters clear");
                        unsigned* stats=p1_stats_enabled()?pool+p1_pool_words()-p1_stats_words:nullptr;
                        if(stats)hip_check(hipMemsetAsync(stats,0,p1_stats_words*sizeof(unsigned),stream),"qpf2k P1 stats clear");
                        const P1Args pa{pool,pool+1,stats,batches,lag,G,Dn,lag==65535U?1U:0U};
                        const dim3 grid((G+Dn)*batches);
                        // qpf2k/moe-mi: P1 + DA16 (hip_moe_prefill_p1da16.inc) when STRIX_QPF2K_MOE_DA16=1. Same bits.
                        const bool p1da16=prefill_da16()&&request.shape.rows<=max_rows;
                        unsigned* arrive=nullptr;uint4* image=nullptr;
                        if(p1da16) {
                            prefill_da16_flag()=true;
                            static bool seen16=false;
                            if(!seen16){seen16=true;std::fprintf(stderr,"qpf2k-moe-mi p1+da16 active tune=%u\n",Tune);}
                            if(batches>da16_counter_words())throw std::invalid_argument("qpf2k DA16 batch counters exceed the pool");
                            arrive=da16_counters();image=da16_image();
                            hip_check(hipMemsetAsync(arrive,0,static_cast<std::size_t>(batches)*sizeof(unsigned),stream),"qpf2k P1+DA16 counters clear");
                        }
                        const auto go=[&]<bool QG,bool QD>(){
                            if(p1da16)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(p1_prefill_f16x_da16<QG,QD,Tune>),grid,dim3(Threads),0,stream,
                                gate,up,down_weights,rows,request.shape.hidden,request.shape.rows,a16,pa,arrive,image);
                            else
                            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(p1_prefill_f16x<QG,QD,Tune>),grid,dim3(Threads),0,stream,
                                gate,up,down_weights,rows,request.shape.hidden,request.shape.rows,a16,pa);
                        };
                        if(q5k){if(down_type==7U)go.template operator()<true,true>();else go.template operator()<true,false>();}
                        else {if(down_type==7U)go.template operator()<false,true>();else go.template operator()<false,false>();}
                        hip_check(hipGetLastError(),"FP16 prefill WMMA gate/up + down (qpf2k P1)");
                        return;
                    }
                    if(core&1024U) {
                        // qpf2k G3 core (hip_moe_prefill_g3.inc): same bits. Launch witness once per (tune, core).
                        static bool seen[8192]{};
                        if(!seen[core]){seen[core]=true;std::fprintf(stderr,"qpf2k-moe g3 active tune=%u core=%u\n",Tune,core);}
                        const unsigned probe=(core>>11U)&3U;
                        const auto by_probe=[&](const auto& f){
                            if(probe==1U)f.template operator()<1U>();else if(probe==2U)f.template operator()<2U>();
                            else if(probe==3U)f.template operator()<3U>();else f.template operator()<0U>();
                        };
                        // Depth (bit 5: 2 stages in flight; c22: depth 3 spills ~0.5 KB at BM 256): probes only at depth 1.
                        const auto by_depth=[&](const auto& f){
                            if(core&32U)f.template operator()<2U,0U>();else by_probe([&]<unsigned P>(){f.template operator()<1U,P>();});
                        };
                        const auto gu=[&]<unsigned BM>(){by_depth([&]<unsigned D,unsigned P>(){
                            const dim3 grid(request.shape.rows/128U,batches);
                            if(q5k)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(g3_project<true,BM,P,D>),grid,dim3(2U*BM),0,stream,gate,up,rows,request.shape.hidden,request.shape.rows,a16,cap);
                            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(g3_project<false,BM,P,D>),grid,dim3(2U*BM),0,stream,gate,up,rows,request.shape.hidden,request.shape.rows,a16,cap);
                        });};
                        const auto dn=[&]<unsigned BM>(){by_depth([&]<unsigned D,unsigned P>(){
                            const dim3 grid(request.shape.hidden/256U,batches);
                            if(down_type==7U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(g3_down<true,BM,P,D>),grid,dim3(2U*BM),0,stream,down_weights,rows,request.shape.hidden,request.shape.rows,cap);
                            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(g3_down<false,BM,P,D>),grid,dim3(2U*BM),0,stream,down_weights,rows,request.shape.hidden,request.shape.rows,cap);
                        });};
                        if(core&16U) {
                            if(q5k)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x<true,Tune>),project_grid,dim3(Threads),0,stream,
                                gate,up,rows,request.shape.hidden,request.shape.rows,a16);
                            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x<false,Tune>),project_grid,dim3(Threads),0,stream,
                                gate,up,rows,request.shape.hidden,request.shape.rows,a16);
                        } else if(core&2U)gu.template operator()<128U>();
                        else gu.template operator()<256U>();
                        hip_check(hipGetLastError(),"FP16 prefill WMMA gate/up projection (g3)");
                        if(core&4U) {
                            const dim3 down_grid(request.shape.hidden/Tile::Columns,batches);
                            if(down_type==7U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16x<true,Tune>),down_grid,dim3(Threads),0,
                                stream,down_weights,rows,request.shape.hidden,request.shape.rows,FuseNone{});
                            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16x<false,Tune>),down_grid,dim3(Threads),0,
                                stream,down_weights,rows,request.shape.hidden,request.shape.rows,FuseNone{});
                        } else if(core&2U)dn.template operator()<128U>();
                        else dn.template operator()<256U>();
                        hip_check(hipGetLastError(),"FP16 prefill WMMA down (g3)");
                        return;
                    }
                    const auto run=[&]<unsigned Core>() {
                        // Launch witness (engine gates): once per process and (tune, core).
                        static const bool witness=[]{std::fprintf(stderr,"qpf2k-moe core2 active tune=%u core=%u\n",Tune,Core);return true;}();
                        (void)witness;
                        if(q5k)prefill_resources<project_quantized_prefill_f16x<true,Tune,Core>,F16TileX<Tune,Core>::Threads>("gate_up_q5k_core2",Tune+1000U*Core);
                        else prefill_resources<project_quantized_prefill_f16x<false,Tune,Core>,F16TileX<Tune,Core>::Threads>("gate_up_q4k_core2",Tune+1000U*Core);
                        if(down_type==7U)prefill_resources<down_prefill_f16x<true,Tune,Core>,Threads>("down_q51_core2",Tune+1000U*Core);
                        else prefill_resources<down_prefill_f16x<false,Tune,Core>,Threads>("down_q80_core2",Tune+1000U*Core);
                        using TX=F16TileX<Tune,Core>;
                        const dim3 pgrid(request.shape.rows/(TX::Columns/2U),batches);
                        if(q5k)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x<true,Tune,Core>),pgrid,dim3(TX::Threads),0,stream,
                            gate,up,rows,request.shape.hidden,request.shape.rows,a16);
                        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x<false,Tune,Core>),pgrid,dim3(TX::Threads),0,stream,
                            gate,up,rows,request.shape.hidden,request.shape.rows,a16);
                        if constexpr((Core&256U)!=0U&&(Core&64U)!=0U) {
                            // Split: the lone batches of the 256-row launch run as 128-row CTAs (same per-output chains).
                            constexpr unsigned CN=Core&~64U;
                            using TN=F16TileX<Tune,CN>;
                            const dim3 ngrid(request.shape.rows/(TN::Columns/2U),batches);
                            if(q5k)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x<true,Tune,CN>),ngrid,dim3(TN::Threads),0,stream,
                                gate,up,rows,request.shape.hidden,request.shape.rows,a16);
                            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x<false,Tune,CN>),ngrid,dim3(TN::Threads),0,stream,
                                gate,up,rows,request.shape.hidden,request.shape.rows,a16);
                        }
                        hip_check(hipGetLastError(),"FP16 prefill WMMA gate/up projection (core2)");
                        const dim3 down_grid(request.shape.hidden/Tile::Columns,batches);
                        FuseArgT<Core> fa{};
                        if constexpr((Core&512U)!=0U) {
                            fa=FuseArgs{fuse_counter_pool(),request.shape.top_k,request.shape.hidden/Tile::Columns,count};
                            hip_check(hipMemsetAsync(fa.count,0,(static_cast<std::size_t>(count)*fa.tiles+1U)*sizeof(unsigned),stream),"fused merge counters clear");
                            prefill_fused_flag()=true;
                        }
                        // STRIX_QPF2K_MOE_UNPIN: the pinned values run the same body without the occupancy pin (same bits).
                        const auto down_core2=[&]<bool Q51>() {
                            // Unpinned instantiations only under kCapRegisterForms (prefill_core2_unpin() declines elsewhere).
                            if constexpr(prefill_core2_min_waves(Tune,Core)>1U) if(prefill_core2_unpin()) if constexpr(strix::core::kCapRegisterForms) {
                                static const bool unpinned=[]{std::fprintf(stderr,"qpf2k-moe core2 down unpinned tune=%u core=%u\n",Tune,Core);return true;}();
                                (void)unpinned;
                                prefill_resources<down_prefill_f16x_unpinned<Q51,Tune,Core>,Threads>(Q51?"down_q51_core2_unpinned":"down_q80_core2_unpinned",Tune+1000U*Core);
                                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16x_unpinned<Q51,Tune,Core>),down_grid,dim3(Threads),0,
                                    stream,down_weights,rows,request.shape.hidden,request.shape.rows,fa);
                                return;
                            }
                            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16x<Q51,Tune,Core>),down_grid,dim3(Threads),0,
                                stream,down_weights,rows,request.shape.hidden,request.shape.rows,fa);
                        };
                        if(down_type==7U)down_core2.template operator()<true>();
                        else down_core2.template operator()<false>();
                        hip_check(hipGetLastError(),"FP16 prefill WMMA down (core2)");
                    };
                    switch(core&~8U) {
                    case 3U: run.template operator()<3U>(); break;
                    case 5U: run.template operator()<5U>(); break;
                    case 7U: run.template operator()<7U>(); break;
                    case 17U: run.template operator()<17U>(); break;
                    case 33U: run.template operator()<33U>(); break;
                    case 49U: run.template operator()<49U>(); break;
                    case 65U: if constexpr(Tune==82U) run.template operator()<65U>(); else run.template operator()<1U>(); break;
                    case 81U: if constexpr(Tune==82U) run.template operator()<81U>(); else run.template operator()<17U>(); break;
                    case 97U: if constexpr(Tune==82U) run.template operator()<97U>(); else run.template operator()<33U>(); break;
                    case 129U: run.template operator()<129U>(); break;
                    case 513U: run.template operator()<513U>(); break;
                    case 641U: run.template operator()<641U>(); break;
                    case 321U: if constexpr(Tune==82U) run.template operator()<321U>(); else run.template operator()<1U>(); break;
                    case 449U: if constexpr(Tune==82U) run.template operator()<449U>(); else run.template operator()<129U>(); break;
                    case 145U: run.template operator()<145U>(); break;
                    default: run.template operator()<1U>(); break;
                    }
                    return;
                }
                // qpf2k/moe-mi DA16 (STRIX_QPF2K_MOE_DA16=1, hip_moe_prefill_da16.inc): the last gate/up tile of a batch writes the
                // batch's FP16 down operand image once; the down stages it as a copy. Same bits.
                if constexpr(Tune==80U||Tune==82U||Tune==88U) if(prefill_da16()&&request.shape.rows<=max_rows&&request.shape.rows%64U==0U&&
                    request.shape.hidden/64U>=5U&&request.shape.rows/64U>=5U) {
                    prefill_da16_flag()=true;
                    static const bool witness=[]{std::fprintf(stderr,"qpf2k-moe-mi da16 active\n");return true;}();(void)witness;
                    if(batches>da16_counter_words())throw std::invalid_argument("qpf2k DA16 batch counters exceed the pool");
                    unsigned* arrive=da16_counters();
                    uint4* image=da16_image();
                    prefill_da16_mark(0U,stream);
                    hip_check(hipMemsetAsync(arrive,0,static_cast<std::size_t>(batches)*sizeof(unsigned),stream),"qpf2k DA16 counters clear");
                    // Plain BF16 slot image (K-quant prompt envelope, Q5_1 down triplet; enqueue_prefill checked
                    // q51_prompt::route_bf16_refusal): the base DA16 organization with the packed BF16 down. The tier split,
                    // the TILE64 down and the LDS epilogue store BF16 words only on the certificate path: kept off here.
                    namespace qp=::strix::moe_q4k_a8::q51_prompt;
                    const bool plain_bf16=rows.route_bf16&&rows.route_bf16_plain&&!certificate;
                    const qp::Organizations orgs=qp::route_bf16_organizations(plain_bf16,{
                        Tune==82U&&strix::moe_route_organizations(rows.route_i8,prefill_tiers()!=0,false,false).tiers,
                        false,prefill_down_lds_admitted(rows)});
                    if(plain_bf16) {
                        static const bool bf16_witness=[]{std::fprintf(stderr,"qpf2k-moe-mi da16 BF16 slots active (packed BF16 slot image, "
                            "no certificate; K-quant prompt envelope Q5_1 down, FAST/TURBO unqualified)\n");return true;}();(void)bf16_witness;
                    }
                    // Tunes 80/88 already have 64-row CTAs; retain their launch path.
                    if constexpr(Tune==82U) if(orgs.tiers) {
                        if(prefill_tile64()) {
                            static const bool declined=[] {
                                std::fprintf(stderr,"qpf2k moe tile64 declined: tier organization active\n");return true;
                            }();(void)declined;
                        }
                        unsigned* narrow=prefill_tier_lists();
                        unsigned* full=narrow+da16_counter_words()+1U;
                        hip_check(hipMemsetAsync(narrow,0,sizeof(unsigned),stream),"DA16 narrow count clear");
                        hip_check(hipMemsetAsync(full,0,sizeof(unsigned),stream),"DA16 full count clear");
                        prefill_tier_resources<build_prefill_tiers>();
                        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, build_prefill_tiers,dim3((batches+255U)/256U),dim3(256),0,stream,rows,narrow,full);
                        hip_check(hipGetLastError(),"DA16 tier lists");
                        const bool reuse=prefill_hdr_reuse(q20||qpf2k::gsq_model);
                        if(prefill_tiers()==2)
                            launch_prefill_tier<88U>(gate,up,rows,request.shape.hidden,request.shape.rows,a16,arrive,image,narrow,batches,q5k,reuse,stream);
                        else launch_prefill_tier<Tune&~2U>(gate,up,rows,request.shape.hidden,request.shape.rows,a16,arrive,image,narrow,batches,q5k,reuse,stream);
                        if constexpr(Tune==82U)launch_prefill_tier<82U>(gate,up,rows,request.shape.hidden,request.shape.rows,a16,arrive,image,full,batches,q5k,reuse,stream);
                        prefill_da16_mark(1U,stream);
                        if(prefill_tiers()==2)
                            launch_prefill_down_tier<88U>(down_weights,rows,request.shape.hidden,request.shape.rows,image,narrow,batches,down_type==7U,certificate,stream);
                        else launch_prefill_down_tier<Tune&~2U>(down_weights,rows,request.shape.hidden,request.shape.rows,image,narrow,batches,down_type==7U,certificate,stream);
                        if constexpr(Tune==82U)launch_prefill_down_tier<82U>(down_weights,rows,request.shape.hidden,request.shape.rows,image,full,batches,down_type==7U,certificate,stream);
                        prefill_da16_mark(2U,stream);
                        prefill_tiers_flag()=prefill_tiers();
                        prefill_certificate_flag()=certificate;
                        return;
                    }
                    // TILE64 (bit 0 gate/up, bit 1 down) is default OFF until node timing, admitted only for the 128-row DA16 tune.
                    // Q5_K gate/up always retains its incumbent specialization.
                    // Keep individually qualified organizations independent until joint native gates exist.
                    const unsigned asked_tile64=Tune==82U&&!q20&&(down_type==7U||down_type==8U)?prefill_tile64():0U;
                    // Route I8: the TILE64 down stores BF16 route words (declined with the route I8 notice); gate/up stays.
                    const unsigned requested_tile64=strix::moe_route_organizations(rows.route_i8,false,false,(asked_tile64&2U)!=0U).tile64_down&&
                        !plain_bf16?asked_tile64:(asked_tile64&~2U);
                    const unsigned tile64=orgs.down_lds?0U:requested_tile64;
                    if(requested_tile64&&!tile64) {
                        static const bool declined=[] {
                            std::fprintf(stderr,"qpf2k moe tile64 declined: LDS epilogue organization active\n");return true;
                        }();(void)declined;
                    }
                    if(((tile64&1U)&&!q5k)||(tile64&2U)){prefill_tile64_flag()=true;static const bool t64_witness=[]{std::fprintf(stderr,"qpf2k moe tile64 active\n");return true;}();(void)t64_witness;}
                    if constexpr(Tune==80U||Tune==82U||Tune==88U) {
                        if(direct)direct_project.template operator()<true>(arrive,image);
                    }
                    // FAST STRIX_QPF2K_MOE_H_FP16 on this (mi) DA16 gate/up (strix/moe_q51_prompt_plan.hpp h16_refusal): the
                    // header-reuse DA16 entry storing FP16 h with a tile exponent; the image writer rescales it, the down is
                    // unchanged. Until this dispatch only the K-quant envelope schedule (enqueue_prefill_kquant) read the lever,
                    // so the Q5_1 down triplet (Qwen4) never engaged it. A one-time resource check keeps the incumbent's
                    // residency (no private memory, <= 192 VGPRs) or declines.
                    bool h16=false;
                    if constexpr(Tune==80U||Tune==82U||Tune==88U) {
                        qp::H16Schedule hs;
                        hs.requested=prefill_h_fp16_requested();hs.baseline=::strix::qpf2k::baseline;hs.tune=Tune;
                        hs.gsq=q20||qpf2k::gsq_model;hs.h32=false;hs.tiers=false;   // the tier organization returned above
                        hs.tile64_gate=(tile64&1U)!=0U&&!q5k;hs.direct_b=direct_b_ran();
                        hs.scale_reuse=!q5k&&prefill_scale_reuse_requested()&&Tune==strix::moe_core::KQuantScaleReuse::tune;
                        hs.intermediate=request.shape.rows;hs.tile_outputs=F16Tile<80U>::Columns/2U;
                        const char* why=qp::h16_refusal(hs);   // tune 88 (no H16 instantiation) is refused here
                        if constexpr(Tune!=88U)
                            if(!why&&!(q5k?prefill_h16_mi_resources<true,Tune>():prefill_h16_mi_resources<false,Tune>()))
                                why="resource check (residency loss, private memory or more than 192 VGPRs)";
                        h16=why==nullptr;
                        if(hs.requested&&why)
                            strix::profile::record_decline({"STRIX_QPF2K_MOE_H_FP16","1","FP32 h",strix::profile::DeclineOrigin::backend,{},
                                std::string("phase=prefill qpf2k-moe-mi da16 gate/up: ")+why},std::cerr);
                        if(h16) {
                            static const bool h16_witness=[]{std::fprintf(stderr,"qpf2k-moe-mi da16 FP16 h active (FAST, tune=%u): gate/up stores "
                                "FP16 h + tile exponent, image writer rescales\n",Tune);return true;}();(void)h16_witness;
                        }
                    }
                    if(direct_b_ran()) {} else
                    if((tile64&1U)&&!q5k) {
                        launch_tile64_project(gate,up,rows,request.shape.hidden,request.shape.rows,a16,arrive,image,batches,stream,
                            prefill_hdr_reuse(q20||qpf2k::gsq_model));
                    } else if(h16) {
                        detail::launch_f16x_da16_mg(q5k,Tune,project_grid,stream,gate,up,rows,request.shape.hidden,request.shape.rows,
                            const_cast<uint4*>(a16),arrive,image,true);
                    } else if(prefill_hdr_reuse(q20||qpf2k::gsq_model)) {
                        static const bool hdr_witness=[]{std::fprintf(stderr,"qpf2k moe gate/up header reuse active\n");return true;}();(void)hdr_witness;
                        if(q5k)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x_da16_mg<true,Tune>),project_grid,dim3(Threads),0,stream,
                            gate,up,rows,request.shape.hidden,request.shape.rows,a16,arrive,image);
                        else launch_da16_q4k_hdr<Tune>(kr_tail,project_grid,a16,arrive,image,
                            tile64!=0U||direct_b_requested()||prefill_small()!=0U||prefill_core2()!=0U);
                    } else
                    if(q5k)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x_da16<true,Tune>),project_grid,dim3(Threads),0,stream,
                        gate,up,rows,request.shape.hidden,request.shape.rows,a16,arrive,image);
                    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x_da16<false,Tune>),project_grid,dim3(Threads),0,stream,
                        gate,up,rows,request.shape.hidden,request.shape.rows,a16,arrive,image);
                    hip_check(hipGetLastError(),"FP16 prefill WMMA gate/up projection (DA16)");
                    prefill_da16_mark(1U,stream);
                    prefill_stage_reached(2U,stream);
                    const dim3 down_grid(request.shape.hidden/Tile::Columns,batches);
                    if(tile64&2U) {
                        launch_tile64_down_mode(down_type==7U,certificate,down_weights,rows,request.shape.hidden,request.shape.rows,image,batches,stream);
                        hip_check(hipGetLastError(),"FP16 prefill WMMA down (TILE64)");
                        if(certificate)prefill_certificate_flag()=true;
                        prefill_da16_mark(2U,stream);
                        return;
                    }
                    if constexpr(Tune==82U||Tune==80U||Tune==88U) if(certificate) {  // 80 = 82 below 96 assignments per expert; 88 = 80 with XOR rows
                        if(prefill_down_lds_admitted(rows)) {
                            launch_prefill_down_tier<Tune>(down_weights,rows,request.shape.hidden,request.shape.rows,image,nullptr,batches,down_type==7U,true,stream);
                            prefill_certificate_flag()=true;
                            prefill_da16_mark(2U,stream);
                            return;
                        }
                        if(rows.route_i8) {
                            if(down_type==7U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16_certificate_i8,true,Tune),down_grid,dim3(Threads),0,
                                stream,down_weights,rows,request.shape.hidden,request.shape.rows,image,request.shape.top_k);
                            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16_certificate_i8,false,Tune),down_grid,dim3(Threads),0,
                                stream,down_weights,rows,request.shape.hidden,request.shape.rows,image,request.shape.top_k);
                        } else if(rows.route_bf16) {
                            if(down_type==7U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16_certificate_bf16,true,Tune),down_grid,dim3(Threads),0,
                                stream,down_weights,rows,request.shape.hidden,request.shape.rows,image);
                            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16_certificate_bf16,false,Tune),down_grid,dim3(Threads),0,
                                stream,down_weights,rows,request.shape.hidden,request.shape.rows,image);
                        } else {
                            if(down_type==7U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16_certificate,true,Tune),down_grid,dim3(Threads),0,
                                stream,down_weights,rows,request.shape.hidden,request.shape.rows,image);
                            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16_certificate,false,Tune),down_grid,dim3(Threads),0,
                                stream,down_weights,rows,request.shape.hidden,request.shape.rows,image);
                        }
                        hip_check(hipGetLastError(),"FP16 prefill WMMA down (DA16 certificate)");
                        prefill_certificate_flag()=true; // publish only after the entire producer chain was enqueued
                        prefill_da16_mark(2U,stream);
                        return;
                    }
                    if(orgs.down_lds) {
                        launch_prefill_down_tier<Tune>(down_weights,rows,request.shape.hidden,request.shape.rows,image,nullptr,batches,down_type==7U,false,stream);
                        prefill_da16_mark(2U,stream);
                        return;
                    }
                    if(plain_bf16) {
                        // The packed BF16 slot image (moe_route_bf16_store_pair) the envelope's ordered merge reads.
                        // The organizations kept off above for this writer (their BF16 stores need the certificate).
                        if(prefill_tiers()!=0||prefill_down_lds()||(prefill_tile64()&2U))
                            strix::profile::record_decline({"STRIX_QPF2K_MOE_TIERS/DOWN_LDS_EPI/TILE64","1","base DA16 down",
                                strix::profile::DeclineOrigin::backend,{},"phase=prefill qpf2k-moe-mi da16 BF16 slots: the tier split, "
                                "LDS epilogue and TILE64 down write BF16 slots only with the certificate"},std::cerr);
                        if(down_type==7U)prefill_resources_at(reinterpret_cast<const void*>(STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16_bf16,true,Tune)),
                            "down_q51_da16_bf16",Tune,Threads);
                        else prefill_resources_at(reinterpret_cast<const void*>(STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16_bf16,false,Tune)),
                            "down_q80_da16_bf16",Tune,Threads);
                        if(down_type==7U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16_bf16,true,Tune),down_grid,dim3(Threads),0,
                            stream,down_weights,rows,request.shape.hidden,request.shape.rows,image);
                        else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16_bf16,false,Tune),down_grid,dim3(Threads),0,
                            stream,down_weights,rows,request.shape.hidden,request.shape.rows,image);
                        hip_check(hipGetLastError(),"FP16 prefill WMMA down (DA16, plain BF16 slots)");
                        prefill_da16_mark(2U,stream);
                        return;
                    }
                    if(down_type==7U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16,true,Tune),down_grid,dim3(Threads),0,
                        stream,down_weights,rows,request.shape.hidden,request.shape.rows,image);
                    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16,false,Tune),down_grid,dim3(Threads),0,
                        stream,down_weights,rows,request.shape.hidden,request.shape.rows,image);
                    hip_check(hipGetLastError(),"FP16 prefill WMMA down (DA16)");
                    prefill_da16_mark(2U,stream);
                    return;
                }
                // Every schedule below stores FP32 slots: a plain BF16 slot image must have taken the DA16 branch above
                // (enqueue_prefill admitted it on the same predicate), so reaching here is a logic error, not a fallback.
                if(rows.route_bf16_plain)throw std::logic_error("MoE plain route BF16 reached a schedule without its BF16 slot writer");
                // qpf2k/moe-mi SMALL (STRIX_QPF2K_MOE_SMALL=<rows>, hip_moe_prefill_small.inc): gate/up batches with <= rows assignments
                // run the core2 depth-3 body, the others the base body, in one launch; the base down. Same bits.
                if constexpr(Tune==80U||Tune==82U) if(const unsigned small=prefill_small();small!=0U&&
                    request.shape.hidden/64U>=5U&&request.shape.rows/64U>=5U) {
                    prefill_small_flag()=true;
                    static const bool witness=[]{std::fprintf(stderr,"qpf2k-moe-mi small active\n");return true;}();(void)witness;
                    if(q5k)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x_small<true,Tune>),project_grid,dim3(Threads),0,stream,
                        gate,up,rows,request.shape.hidden,request.shape.rows,a16,small);
                    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x_small<false,Tune>),project_grid,dim3(Threads),0,stream,
                        gate,up,rows,request.shape.hidden,request.shape.rows,a16,small);
                    hip_check(hipGetLastError(),"FP16 prefill WMMA gate/up projection (SMALL)");
                    const dim3 down_grid(request.shape.hidden/Tile::Columns,batches);
                    if(down_type==7U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16x<true,Tune>),down_grid,dim3(Threads),0,
                        stream,down_weights,rows,request.shape.hidden,request.shape.rows,FuseNone{});
                    else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16x<false,Tune>),down_grid,dim3(Threads),0,
                        stream,down_weights,rows,request.shape.hidden,request.shape.rows,FuseNone{});
                    hip_check(hipGetLastError(),"FP16 prefill WMMA down (SMALL: base down)");
                    return;
                }
                if constexpr(Tune==80U||Tune==82U||Tune==88U) {
                    if(direct)direct_project.template operator()<false>(nullptr,nullptr);
                }
                if(direct_b_ran()) {} else
                if(q5k)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x<true,Tune>),project_grid,dim3(Threads),0,stream,
                    gate,up,rows,request.shape.hidden,request.shape.rows,a16);
                else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x<false,Tune>),project_grid,dim3(Threads),0,stream,
                    gate,up,rows,request.shape.hidden,request.shape.rows,a16);
                hip_check(hipGetLastError(),"FP16 prefill WMMA gate/up projection");
                const dim3 down_grid(request.shape.hidden/Tile::Columns,batches);
                if(down_type==7U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16x<true,Tune>),down_grid,dim3(Threads),0,
                    stream,down_weights,rows,request.shape.hidden,request.shape.rows,FuseNone{});
                else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16x<false,Tune>),down_grid,dim3(Threads),0,
                    stream,down_weights,rows,request.shape.hidden,request.shape.rows,FuseNone{});
                hip_check(hipGetLastError(),"FP16 prefill WMMA down");
            } else {
            constexpr unsigned Threads=256U,Outs=Threads/2U;
            if(q5k)prefill_resources<project_quantized_prefill_f16<true,Tune>,Threads>("gate_up_q5k",Tune);
            else prefill_resources<project_quantized_prefill_f16<false,Tune>,Threads>("gate_up_q4k",Tune);
            if(down_type==7U)prefill_resources<down_prefill_f16<true,Tune>,Threads>("down_q51",Tune);
            else prefill_resources<down_prefill_f16<false,Tune>,Threads>("down_q80",Tune);
            const dim3 project_grid(request.shape.rows/Outs,batches);
            if(q5k)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16<true,Tune>),project_grid,dim3(Threads),0,stream,
                gate,up,rows,request.shape.hidden,request.shape.rows);
            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16<false,Tune>),project_grid,dim3(Threads),0,stream,
                gate,up,rows,request.shape.hidden,request.shape.rows);
            hip_check(hipGetLastError(),"FP16 prefill WMMA gate/up projection");
            const dim3 down_grid(request.shape.hidden/Threads,batches);
            if(down_type==7U)STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16<true,Tune>),down_grid,dim3(Threads),0,
                stream,down_weights,rows,request.shape.hidden,request.shape.rows);
            else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(down_prefill_f16<false,Tune>),down_grid,dim3(Threads),0,
                stream,down_weights,rows,request.shape.hidden,request.shape.rows);
            hip_check(hipGetLastError(),"FP16 prefill WMMA down");
            }
}
}  // namespace
#endif
#if STRIX_KR_PART(3)
void detail::prefill_tail_f16_tunes(const PrefillTail& kr_tail) {
    const unsigned tune=kr_tail.tune;
        const auto launch=[&]<unsigned Tune>(){prefill_f16_launch<Tune>(kr_tail);};
        [&]<unsigned... T>(std::integer_sequence<unsigned,T...>){(void)((tune==T&&(launch.template operator()<T>(),true))||...);}
            (std::make_integer_sequence<unsigned,32U>{});
        // 64..95 without the tunes of prefill_tail_f16_production (80, 82, 88).
        [&]<unsigned... T>(std::integer_sequence<unsigned,T...>){(void)((tune==T&&(launch.template operator()<T>(),true))||...);}
            (std::integer_sequence<unsigned,64U,65U,66U,67U,68U,69U,70U,71U,72U,73U,74U,75U,76U,77U,78U,79U,81U,83U,84U,85U,86U,87U,
                89U,90U,91U,92U,93U,94U,95U>{});
        // Diagnostic attribution tunes: 16, 18, 80 or 82 plus one or two of the bits 256/512/1024, or 82 plus 2048/4096.
        [&]<unsigned... T>(std::integer_sequence<unsigned,T...>){(void)((tune==T&&(launch.template operator()<T>(),true))||...);}
            (std::integer_sequence<unsigned,272U,528U,1040U,1552U,274U,530U,1042U,1554U,336U,592U,1104U,2130U,4178U,338U,594U>{});
        // qpf2k/moe attribution (82 + 8192 hot A, + 16384 hot B, + 32768 no down raw-dot stores; wrong bits by design).
        [&]<unsigned... T>(std::integer_sequence<unsigned,T...>){(void)((tune==T&&(launch.template operator()<T>(),true))||...);}
            (std::integer_sequence<unsigned,8274U,16466U,24658U,32850U>{});
}
#endif
#if STRIX_KR_PART(4)
void detail::prefill_tail_f16_production(const PrefillTail& kr_tail) {
    STRIX_KR_PREFILL_TAIL_LOCALS(kr_tail)
        static const bool skew128=strix::envcfg::flag("STRIX_QPF2K_MOE_SKEW128",false);
        if(skew128 && form==3 && tune==82U && !certificate && !rows.route_bf16 && !rows.route_i8 &&
           strix::moe_core::GroupedF16Skew128::admits(cap,request.shape.hidden,request.shape.rows)) {
            const bool q51=down_type==7U;
            const bool admitted=q5k ? (q51 ? prefill_skew128_resources<true,true>() : prefill_skew128_resources<true,false>())
                                   : (q51 ? prefill_skew128_resources<false,true>() : prefill_skew128_resources<false,false>());
            if(admitted) {
                constexpr unsigned t=kF16Skew128Tune;
                using Tile=F16Tile<t>;
                const dim3 threads(Tile::Threads), project_grid(request.shape.rows/(Tile::Columns/2U),batches),
                    down_grid(request.shape.hidden/Tile::Columns,batches);
                const auto* a16=f16_prefill_a16();
                if(q5k) STRIX_HIP_LAUNCH_GGL(Rdna3Layout,HIP_KERNEL_NAME(project_quantized_prefill_f16x<true,t>),project_grid,threads,0,stream,
                    gate,up,rows,request.shape.hidden,request.shape.rows,a16);
                else STRIX_HIP_LAUNCH_GGL(Rdna3Layout,HIP_KERNEL_NAME(project_quantized_prefill_f16x<false,t>),project_grid,threads,0,stream,
                    gate,up,rows,request.shape.hidden,request.shape.rows,a16);
                hip_check(hipGetLastError(),"FP16 prefill skew128 gate/up");
                if(q51) STRIX_HIP_LAUNCH_GGL(Rdna3Layout,HIP_KERNEL_NAME(down_prefill_f16x<true,t>),down_grid,threads,0,stream,
                    down_weights,rows,request.shape.hidden,request.shape.rows,FuseNone{});
                else STRIX_HIP_LAUNCH_GGL(Rdna3Layout,HIP_KERNEL_NAME(down_prefill_f16x<false,t>),down_grid,threads,0,stream,
                    down_weights,rows,request.shape.hidden,request.shape.rows,FuseNone{});
                hip_check(hipGetLastError(),"FP16 prefill skew128 down");
                prefill_last_tune_value()=t;
                return;
            }
        }
        const auto launch=[&]<unsigned Tune>(){prefill_f16_launch<Tune>(kr_tail);};
        [&]<unsigned... T>(std::integer_sequence<unsigned,T...>){(void)((tune==T&&(launch.template operator()<T>(),true))||...);}
            (std::integer_sequence<unsigned,80U,82U,88U>{});
}
// Route I8 admission of the DA16 certificate writers (enqueue_prefill, part 0).
void detail::prefill_route_i8_admit(unsigned tune,unsigned down_type) {
        const auto resources=[&]<unsigned Tune>() {
            if(down_type==7U)prefill_route_i8_resources<true,Tune>();else prefill_route_i8_resources<false,Tune>();
        };
        if(tune==80U)resources.template operator()<80U>();
        else if(tune==82U)resources.template operator()<82U>();
        else resources.template operator()<88U>(); // BF16 admission above fixes the tune set.
}
// Gate / up DA16 with header reuse for the K-quant envelope (enqueue_prefill_kquant, part 2).
void detail::launch_f16x_da16_mg(bool q5k,unsigned tune,dim3 project_grid,hipStream_t stream,const unsigned char* gate,
    const unsigned char* up,const PrefillRows& rows,unsigned hidden,unsigned outputs,uint4* a16,unsigned* arrive,uint4* image,
    bool h16) {
    const auto launch=[&]<bool Q5K,unsigned Tune>() {
        constexpr unsigned Threads=F16Tile<Tune>::Threads;
        if(h16) {
            // FAST (STRIX_QPF2K_MOE_H_FP16): the same body storing FP16 h with a tile exponent; the image writer rescales.
            prefill_resources<project_quantized_prefill_f16x_da16_mg<Q5K,Tune,F16TileX<Tune,0U>,true>,Threads>(
                Q5K?"gate_up_q5k_da16_h16":"gate_up_q4k_da16_h16",Tune);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x_da16_mg<Q5K,Tune,F16TileX<Tune,0U>,true>),
                project_grid,dim3(Threads),0,stream,gate,up,rows,hidden,outputs,a16,arrive,image);
            return;
        }
        prefill_resources<project_quantized_prefill_f16x_da16_mg<Q5K,Tune>,Threads>(Q5K?"gate_up_q5k_da16":"gate_up_q4k_da16",Tune);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x_da16_mg<Q5K,Tune>),project_grid,dim3(Threads),0,stream,
            gate,up,rows,hidden,outputs,a16,arrive,image);
    };
    if(tune==82U){if(q5k)launch.template operator()<true,82U>();else launch.template operator()<false,82U>();}
    else if(tune==80U){if(q5k)launch.template operator()<true,80U>();else launch.template operator()<false,80U>();}
    else throw std::logic_error("K-quant envelope DA16 gate/up: tune outside 80 / 82");
}
// The plain BF16 slot down against the FP32 DA16 down (the kernels prefill_f16_launch selects for the same tune).
bool detail::route_bf16_plain_resources(unsigned tune,unsigned down_type) {
    const auto check=[]<bool Q51,unsigned Tune>()->bool {
        static const bool admitted=[]{
            constexpr unsigned Threads=F16Tile<Tune>::Threads;
            const auto base=STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16,Q51,Tune);
            const auto bf16=STRIX_DA16_ISSUE_KERNEL(down_prefill_f16x_da16_bf16,Q51,Tune);
            hipFuncAttributes a{},b{};int before=0,after=0;
            hip_check(hipFuncGetAttributes(&a,reinterpret_cast<const void*>(base)),"MoE plain route BF16 base attributes");
            hip_check(hipFuncGetAttributes(&b,reinterpret_cast<const void*>(bf16)),"MoE plain route BF16 attributes");
            hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&before,base,static_cast<int>(Threads),0),"MoE plain route BF16 base occupancy");
            hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&after,bf16,static_cast<int>(Threads),0),"MoE plain route BF16 occupancy");
            const bool ok=::strix::moe_q4k_a8::q51_prompt::resources_admitted(b.numRegs,
                static_cast<unsigned long long>(b.localSizeBytes),before,after);
            std::fprintf(stderr,"intprefill-resource %s tune=%u threads=%u vgpr=%d lds=%zu local=%zu resident_blocks_per_mp=%d "
                "(FP32 slots: vgpr=%d lds=%zu local=%zu resident_blocks_per_mp=%d) %s\n",Q51?"down_q51_da16_bf16":"down_q80_da16_bf16",
                Tune,Threads,b.numRegs,b.sharedSizeBytes,b.localSizeBytes,after,a.numRegs,a.sharedSizeBytes,a.localSizeBytes,before,
                ok?"ADMIT":"SKIP");
            return ok;
        }();
        return admitted;
    };
    const auto by_down=[&]<unsigned Tune>(){return down_type==7U?check.template operator()<true,Tune>():check.template operator()<false,Tune>();};
    if(tune==80U)return by_down.template operator()<80U>();
    if(tune==82U)return by_down.template operator()<82U>();
    if(tune==88U)return by_down.template operator()<88U>();
    return false;
}
#endif
#if STRIX_KR_PART(0)
void set_prefill_core2(int core){prefill_core2_override()=core;}
void set_prefill_route(int bits){prefill_route_override()=bits;}
void set_prefill_route_prune(moe_core::RoutePrune prune){prefill_route_prune_slot()=prune;}
void set_prefill_da16(int on){prefill_da16_override()=on;}
void set_prefill_da16_issue(int on){prefill_da16_issue_override()=on;}
void set_prefill_tile64(int on){prefill_tile64_override()=on;}
void set_prefill_test_events(hipEvent_t* events){prefill_test_events()=events;}
void set_prefill_hdr(int on){prefill_hdr_override()=on;}
void set_prefill_tiers(int on){prefill_tiers_override()=on;}
bool prefill_tiers_ran(){return prefill_tiers_flag();}
int prefill_tiers_mode_ran(){return prefill_tiers_flag();}
void set_prefill_down_lds(int on){prefill_down_lds_override()=on;}
bool prefill_down_lds_ran(){return prefill_down_lds_flag();}
void prefill_test_da16_events(const std::array<hipEvent_t,3>* events){prefill_da16_events()=events;}
const void* prefill_test_da16_data(){return da16_image();}
const unsigned* prefill_test_da16_arrivals(){return da16_counters();}
void set_prefill_xor64(int on){prefill_xor64_override()=on;}
unsigned prefill_last_tune(){return prefill_last_tune_value();}
void set_prefill_small(int rows){prefill_small_override()=rows;}
bool prefill_small_ran(){return prefill_small_flag();}
bool prefill_da16_ran(){return prefill_da16_flag();}
bool prefill_tile64_ran(){return prefill_tile64_flag();}
bool prefill_certificate_produced(){return prefill_certificate_flag();}
bool prefill_clear_skipped(){return prefill_clear_skipped_flag();}
void reserve_prefill_pools(unsigned rows, unsigned image_width) {
    // The DA16 image grows to the widest expert any caller declared (the K-quant envelope's I); never shrinks.
    const bool wider=image_width>da16_image_width();
    if(wider)da16_image_width()=image_width;
    prefill_pool_owner().setup(rows, [] {
        (void)f16_prefill_a16(true); (void)da16_image(true);
        if(prefill_tiers())(void)prefill_tier_lists(true);
        (void)da16_counters(true); (void)p1_counter_pool(true);
        (void)fuse_counter_pool(true); (void)csr_mw_scratch(true);
    });
    if(wider)(void)da16_image(true);  // pools already set up at these rows: grow the image alone
}
void reserve_prefill_pools(unsigned rows){reserve_prefill_pools(rows,max_rows);}
std::array<std::uint64_t, 2> prefill_test_image_generations() {
    return {f16_prefill_a16_pool().generation(), da16_image_pool().generation()};
}
void prefill_test_poison_da16(hipStream_t stream, unsigned rows) {
    reserve_prefill_pools(rows);
    hip_check(hipMemsetAsync(da16_image(),0xa5,da16_image_bytes(),stream),"poison DA16 image");
}
const void* prefill_test_da16_image(){return da16_image();}
void prefill_test_poison_a16(hipStream_t stream, unsigned rows) {
    reserve_prefill_pools(rows);
    hip_check(hipMemsetAsync(f16_prefill_a16(),0xa5,static_cast<std::size_t>(prefill_pool_rows())*max_hidden*2U,stream),"poison FP16 prefill A image");
}
bool prefill_fused_merge(){return prefill_fused_flag();}
std::array<unsigned,8> prefill_p1_stats() {
    std::array<unsigned,8> out{};
    hip_check(hipDeviceSynchronize(),"P1 stats sync");
    hip_check(hipMemcpy(out.data(),p1_counter_pool()+p1_pool_words()-p1_stats_words,sizeof(out),hipMemcpyDeviceToHost),"P1 stats read");
    return out;
}
#endif
#if STRIX_KR_PART(4)
namespace {
// The ordered merge's guards and non-finite flag after a fused down (known_moe_prefill_merge_kernel with the dot chain
// already done by the last-arriving down CTA): a row the merge skips (any failure in header[0], a row status, an invalid
// route) keeps the prologue's zero accumulation - the fused tail may have written it, so it is zeroed again here.
__global__ void prefill_merge_check_kernel(PrefillRows v,unsigned* header,unsigned hidden,unsigned experts,unsigned top_k,const unsigned* flag) {
    const unsigned row=blockIdx.y;
    unsigned* status=at(v.status,row);
    float* const acc_row=at(v.clear,row);
    const unsigned out=blockIdx.x*blockDim.x+threadIdx.x;
    // Guards in the merge kernel's order; a skipped row keeps (here: gets back) the prologue's +0 accumulation.
    if(header[0]||*status){if(out<hidden)acc_row[out]=0.0F;return;}
    if(out>=hidden)return;
    for(unsigned slot=0;slot<top_k;++slot)if(at(v.routes,row)[slot]>=experts){acc_row[out]=0.0F;return;}
    float current;
    if(*flag) {
        // Some fused value was non-finite: run the merge kernel's chain itself (same dots, order, instruction), so the
        // header/status race outcome follows the serial merge.
        const float* raw=at(v.rawdots,row);const float* w=at(v.route_weights,row);
        current=moe_core::ordered_slot_sum(raw,w,hidden,out,top_k);
        acc_row[out]=current;
    } else current=acc_row[out];
    if((__float_as_uint(current)&0x7fffffffU)>=0x7f7f8000U){atomicOr(status,8U);atomicOr(header,8U);}
}
} // namespace
void enqueue_prefill_merge_check(const PrefillRows& rows,unsigned count,unsigned hidden,unsigned experts,unsigned top_k,hipStream_t stream) {
    if (!top_k || top_k > moe::kMaxExpandedTopK || top_k > experts)
        throw std::invalid_argument("MoE prefill merge exceeds the routed slot capacity");
    const unsigned* flag=fuse_counter_pool()+static_cast<std::size_t>(count)*(hidden/256U);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, prefill_merge_check_kernel,dim3((hidden+255U)/256U,count),dim3(256),0,stream,rows,rows.csr.summary,hidden,experts,top_k,flag);
    hip_check(hipGetLastError(),"fused merge check");
}
#endif
#if STRIX_KR_PART(6)
std::array<unsigned long long,9> fast_dequant_selftest(unsigned long long seed,unsigned blocks) {
    unsigned long long* counts=nullptr;
    hip_check(hipMalloc(&counts,9U*sizeof(unsigned long long)),"fast dequant self-test allocation");
    hip_check(hipMemset(counts,0,9U*sizeof(unsigned long long)),"fast dequant self-test clear");
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, fast_dequant_selftest_kernel,dim3(blocks),dim3(256),0,nullptr,seed,counts);
    hip_check(hipGetLastError(),"fast dequant self-test launch");
    std::array<unsigned long long,9> out{};
    hip_check(hipMemcpy(out.data(),counts,sizeof(out),hipMemcpyDeviceToHost),"fast dequant self-test read");
    hip_check(hipFree(counts),"fast dequant self-test free");
    return out;
}
std::array<unsigned long long,5> gsq_q20_decode_selftest(unsigned seed,unsigned rows) {
    const unsigned count=64U*rows;
    unsigned char* blocks=nullptr;unsigned long long* counts=nullptr;
    hip_check(hipMalloc(&blocks,18ULL*count+16U),"GSQ Q2_0 decode self-test blocks");
    hip_check(hipMalloc(&counts,5U*sizeof(unsigned long long)),"GSQ Q2_0 decode self-test counts");
    hip_check(hipMemset(counts,0,5U*sizeof(unsigned long long)),"GSQ Q2_0 decode self-test clear");
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gsq_q20_fill_kernel,dim3((count+255U)/256U),dim3(256),0,nullptr,blocks,count,seed);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gsq_q20_decode_kernel,dim3((count+255U)/256U),dim3(256),0,nullptr,blocks,count,counts);
    hip_check(hipGetLastError(),"GSQ Q2_0 decode self-test launch");
    std::array<unsigned long long,5> out{};
    hip_check(hipMemcpy(out.data(),counts,sizeof(out),hipMemcpyDeviceToHost),"GSQ Q2_0 decode self-test read");
    hip_check(hipFree(blocks),"GSQ Q2_0 decode self-test free");hip_check(hipFree(counts),"GSQ Q2_0 decode self-test free");
    return out;
}
std::array<unsigned long long,5> gsq_iq_decode_selftest(std::uint32_t type,unsigned seed,unsigned blocks) {
    if(type!=gsq_a8::type_iq2_s&&type!=gsq_a8::type_iq3_xxs&&type!=gsq_a8::type_iq3_s&&type!=gsq_a8::type_iq4_xs&&type!=gsq_a8::type_iq4_nl)
        throw std::invalid_argument("GSQ IQ decode self-test: not an IQ type");
    const unsigned width=type==gsq_a8::type_iq4_nl?640U:2560U,be=gsq_a8::block_elements(type),per_row=width/be;
    blocks=(blocks+per_row-1U)/per_row*per_row;
    const unsigned groups=blocks*(be/32U);
    unsigned char* bytes=nullptr;unsigned long long* counts=nullptr;
    const std::size_t total=static_cast<std::size_t>(blocks)*gsq_a8::block_bytes(type);
    hip_check(hipMalloc(&bytes,total),"GSQ IQ decode self-test blocks");  // no slack: the decoders read inside the rows
    hip_check(hipMalloc(&counts,3U*sizeof(unsigned long long)),"GSQ IQ decode self-test counts");
    hip_check(hipMemset(counts,0,3U*sizeof(unsigned long long)),"GSQ IQ decode self-test clear");
    const auto run=[&]<std::uint32_t T>() {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gsq_iq_fill_kernel<T>),dim3((blocks+255U)/256U),dim3(256),0,nullptr,bytes,blocks,seed);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gsq_iq_decode_kernel<T>),dim3((groups+255U)/256U),dim3(256),0,nullptr,bytes,groups,width,counts);
    };
    if(type==gsq_a8::type_iq2_s)run.template operator()<gsq_a8::type_iq2_s>();
    else if(type==gsq_a8::type_iq3_xxs)run.template operator()<gsq_a8::type_iq3_xxs>();
    else if(type==gsq_a8::type_iq3_s)run.template operator()<gsq_a8::type_iq3_s>();
    else if(type==gsq_a8::type_iq4_xs)run.template operator()<gsq_a8::type_iq4_xs>();
    else run.template operator()<gsq_a8::type_iq4_nl>();
    hip_check(hipGetLastError(),"GSQ IQ decode self-test launch");
    std::array<unsigned long long,5> out{};
    hip_check(hipMemcpy(out.data(),counts,3U*sizeof(unsigned long long),hipMemcpyDeviceToHost),"GSQ IQ decode self-test read");
    // Coverage of the fixture (host): distinct grid indices (or IQ4 nibble values) and sign patterns over all groups.
    std::vector<unsigned char> host(total);
    hip_check(hipMemcpy(host.data(),bytes,total,hipMemcpyDeviceToHost),"GSQ IQ decode self-test bytes");
    std::vector<char> grid(1024,0),signs(256,0);
    const unsigned bb=gsq_a8::block_bytes(type);
    for(unsigned b=0;b<blocks;++b) {
        const unsigned char* x=host.data()+static_cast<std::size_t>(b)*bb;
        if(type==gsq_a8::type_iq4_nl||type==gsq_a8::type_iq4_xs) {
            const unsigned at=type==gsq_a8::type_iq4_nl?2U:8U;
            for(unsigned i=at;i<bb;++i){grid[x[i]&15U]=1;grid[x[i]>>4U]=1;}
            continue;
        }
        for(unsigned ib=0;ib<8U;++ib) {
            if(type==gsq_a8::type_iq3_s) {
                for(unsigned m=0;m<8U;++m)grid[x[2U+8U*ib+m]|(((x[66U+ib]>>m)&1U)<<8U)]=1;
                for(unsigned l=0;l<4U;++l)signs[x[74U+4U*ib+l]]=1;
            } else if(type==gsq_a8::type_iq3_xxs) {
                for(unsigned m=0;m<8U;++m)grid[x[2U+8U*ib+m]]=1;
                const unsigned aux=static_cast<unsigned>(x[66U+4U*ib])|static_cast<unsigned>(x[67U+4U*ib])<<8U|static_cast<unsigned>(x[68U+4U*ib])<<16U|static_cast<unsigned>(x[69U+4U*ib])<<24U;
                for(unsigned l=0;l<4U;++l)signs[(aux>>(7U*l))&127U]=1;
            } else {
                for(unsigned l=0;l<4U;++l){grid[x[2U+4U*ib+l]|(((x[66U+ib]>>(2U*l))&3U)<<8U)]=1;signs[x[34U+4U*ib+l]]=1;}
            }
        }
    }
    for(const char c:grid)out[3]+=c?1ULL:0ULL;
    for(const char c:signs)out[4]+=c?1ULL:0ULL;
    hip_check(hipFree(bytes),"GSQ IQ decode self-test free");hip_check(hipFree(counts),"GSQ IQ decode self-test free");
    return out;
}
#endif
#if STRIX_KR_PART(0)
void preflight(const Request& request,std::span<const Bindings> rows,const q51_known_rows::Workspace& workspace,hipStream_t stream) {
    (void)prepare(request,rows,workspace,stream);
}
void enqueue(const Request& request,std::span<const Bindings> rows,const q51_known_rows::Workspace& workspace,hipStream_t stream) {
    if(rows.size()>max_union_rows)throw std::invalid_argument("A8 CSR gate/up admission takes at most 32 rows");
    const auto p=prepare(request,rows,workspace,stream);hip_check(hipPeekAtLastError(),"A8 CSR gate/up stale launch error");
    const auto narrow=p.narrow(static_cast<unsigned>(rows.size()));
    STRIX_HIP_LAUNCH(Rdna3Layout, admit_csr<<<1,1,0,stream>>>(narrow,p.csr,static_cast<unsigned>(rows.size()),request.shape.experts,request.shape.top_k));
    hip_check(hipGetLastError(),"A8 CSR gate/up device CSR admission");
#define STRIX_A8_CSR_PROJECT(R) \
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_csr<R>),dim3(request.shape.rows/32U,static_cast<unsigned>(rows.size())*request.shape.top_k), \
        dim3(256),0,stream,reinterpret_cast<const unsigned char*>(rows.front().gate.address), \
        reinterpret_cast<const unsigned char*>(rows.front().up.address),narrow,p.csr,request.shape.hidden,request.shape.rows)
    if(rows.size()==2U){STRIX_A8_CSR_PROJECT(2);}
    else if(rows.size()==4U){STRIX_A8_CSR_PROJECT(4);}
    else {STRIX_A8_CSR_PROJECT(8);}
#undef STRIX_A8_CSR_PROJECT
    hip_check(hipGetLastError(),"A8 CSR shared gate/up projection");
}

void set_prefill_direct_b(int on){direct_b_override()=on;}
bool prefill_direct_b_ran(){return direct_b_ran();}
void suppress_prefill_scale_reuse(bool suppress){prefill_scale_reuse_state().suppressed=suppress;}
bool prefill_scale_reuse_ran(){return prefill_scale_reuse_state().ran;}
const char* prefill_direct_b_reason(){return direct_b_reason();}
#endif
#if STRIX_KR_PART(4)
void prefill_project_test(const PrefillRows& rows,unsigned hidden,unsigned outputs,const unsigned char* gate,
    const unsigned char* up,unsigned batches,unsigned tune,bool direct,hipStream_t stream,DirectBOperands direct_assets,
    unsigned* arrive,uint4* image,bool reuse_decoded_scales) {
    if(batches>da16_counter_words()||!arrive||!image)throw std::invalid_argument("direct B timing completion assets");
    if(reuse_decoded_scales&&(tune!=82U||direct))throw std::invalid_argument("decoded scale reuse requires the tune 82 DA16 reference");
    const auto run=[&]<unsigned Tune>() {
        const uint4* a16=(Tune&16U)?f16_prefill_a16():nullptr;
        if(direct) {
            using DT=DirectBTile<Tune>;
            static bool reported=false;
            if(!reported) {
                prefill_resources_at(reinterpret_cast<const void*>(direct_b_kernel<Tune,true>()),"gate_up_q4k_direct_b_da16",Tune,DT::Threads);
                reported=true;
            }
            launch_prefill_direct_b<Tune,true>(dim3(outputs/DT::Outputs,batches),stream,
                direct_assets.gate,direct_assets.up,rows,hidden,outputs,a16,arrive,image);
        } else {
            const auto launch=[&]<class T>(const char* description) {
                static bool reported=false;
                if(!reported) {
                    prefill_resources_at(reinterpret_cast<const void*>(project_quantized_prefill_f16x_da16_mg<false,Tune,T>),description,Tune,T::Threads);
                    reported=true;
                }
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(project_quantized_prefill_f16x_da16_mg<false,Tune,T>),dim3(outputs/(T::Columns/2U),batches),dim3(T::Threads),0,stream,
                    gate,up,rows,hidden,outputs,a16,arrive,image);
            };
            if constexpr(Tune==82U) {
                if(reuse_decoded_scales) {
                    launch.template operator()<ReuseDecodedScalesTile>("gate_up_q4k_da16_scale_reuse");
                    return;
                }
            }
            launch.template operator()<F16TileX<Tune,0U>>("gate_up_q4k_da16_mg");
        }
    };
    switch(tune){case 80:run.template operator()<80>();break;case 82:run.template operator()<82>();break;
        case 88:run.template operator()<88>();break;default:throw std::invalid_argument("direct B fixture tune");}
    hip_check(hipGetLastError(),"gate/up fixture projection");
}
#endif
#if STRIX_KR_PART(4)  // the probe decodes with the direct B bodies of this part
DirectBFragmentResult direct_b_fragment_test(const unsigned char* raw,const unsigned char* packed,unsigned pairs,bool paired_planes) {
    // Keep the flattened coordinate within 32 bits above the two FP16 values.
    if(!pairs||pairs>(1U<<18U))throw std::invalid_argument("direct B fragment pair count");
    unsigned long long* stats=nullptr;hip_check(hipMalloc(&stats,32),"direct B fragment counters");
    hip_check(hipMemset(stats,0,24),"direct B fragment clear");
    hip_check(hipMemset(stats+3,255,8),"direct B first fragment clear");
    if(paired_planes) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, direct_b_fragment_probe<true>,dim3(2U*pairs),dim3(32),0,nullptr,raw,packed,stats);
    } else {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, direct_b_fragment_probe<false>,dim3(pairs),dim3(32),0,nullptr,raw,packed,stats);
    }
    hip_check(hipGetLastError(),"direct B fragment probe");
    std::array<unsigned long long,4> result{};
    hip_check(hipMemcpy(result.data(),stats,32,hipMemcpyDeviceToHost),"direct B fragment result");
    hip_check(hipFree(stats),"direct B fragment free");
    DirectBFragmentResult out{result[0],result[1],result[2]};
    if(out.mismatched_elements) {
        out.actual=static_cast<unsigned>(result[3]&65535U);out.expected=static_cast<unsigned>((result[3]>>16U)&65535U);
        auto coordinate=result[3]>>32U;
        out.element=coordinate%16U;coordinate/=16U;out.plane=coordinate%16U;coordinate/=16U;
        out.replica=coordinate%2U;coordinate/=2U;out.lane=coordinate%16U;out.unit=static_cast<unsigned>(coordinate/16U);
    }
    return out;
}
#endif
#if STRIX_KR_PART(2)
// Prompt rows adapter of the K-quant envelope (KQuantPromptRows, header): owned scratch, chunks, ordered BF16 merge.
namespace {
struct KQuantPromptScratch {
    unsigned char* base=nullptr;
    std::size_t bytes=0;
    unsigned rows=0,hidden=0,intermediate=0,experts=0,top_k=0;
    unsigned pass_rows=0;  // the pass the scratch was reserved for (kquant_prompt_pass_rows() at reserve)
};
KQuantPromptScratch& kquant_prompt_scratch(){static KQuantPromptScratch s;return s;}
// The pass scratch layout is the shared plan's (the effective config charges the same bytes).
moe_prompt_pass::EnvelopeLayout kquant_prompt_layout(unsigned rows,unsigned hidden,unsigned inter,unsigned experts,
    unsigned top_k,bool compact_rawdots,bool compact_activation) {
    return moe_prompt_pass::envelope_layout(rows,hidden,inter,experts,top_k,compact_rawdots,compact_activation);
}
// BF16 round to nearest even of an FP32 value (NaN stays NaN).
__device__ __forceinline__ unsigned kquant_prompt_bf16(float x) {
    const unsigned u=__float_as_uint(x);
    if((u&0x7f800000U)==0x7f800000U)return (u>>16U)|((u&0xffffU)?0x40U:0U);
    return (u+0x7fffU+((u>>16U)&1U))>>16U;
}
// out[r][2p..2p+1] = BF16(sum over k ascending of w[r][k] * raw[r][k][2p..2p+1]), an FP32 fmaf chain from 0.
// status_or (optional): the OR of every row's envelope status word (row r at status + 64r).
template<bool H32,class Dot>
__global__ __launch_bounds__(256) void kquant_prompt_merge(const Dot* rawdots,const float* weights,std::uint64_t weight_stride,
    unsigned char* output,std::uint64_t output_stride,unsigned hidden,unsigned top_k,const unsigned* status,unsigned* status_or,
    const unsigned* csr_status) {
    constexpr bool CompactBF16=std::is_same_v<Dot,std::uint16_t>;  // BF16 route slots (compact raw dots)
    const unsigned r=blockIdx.y,p=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned error=(H32||CompactBF16)?(status[64U*r]|*csr_status):status[64U*r];
    if(status_or&&p==0U&&error)atomicOr(status_or,error);
    if(2U*p>=hidden)return;
    auto* out=reinterpret_cast<unsigned*>(output+r*output_stride)+p;
    if constexpr(H32||CompactBF16) {
        // A failed shared projection can suppress all down writes in this chunk.
        if(error) { *out=0U; return; }
    }
    const auto* w=reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(weights)+r*weight_stride);
    const Dot* raw=rawdots+static_cast<std::uint64_t>(r)*top_k*hidden+2U*p;
    float a=0.0F,b=0.0F;
    for(unsigned k=0;k<top_k;++k) {
        const auto* slot=raw+static_cast<std::uint64_t>(k)*hidden;
        float2 v;
        if constexpr(std::is_same_v<Dot,std::uint16_t>)
            v=strix::moe_route_bf16_load_pair(slot,0U);
        else v=*reinterpret_cast<const float2*>(slot);
        a=fmaf(w[k],v.x,a);b=fmaf(w[k],v.y,b);
    }
    if constexpr(H32||CompactBF16) {
        if(!isfinite(a)||!isfinite(b)) {
            if(status_or)atomicOr(status_or,projection_nonfinite);
            *out=0U;
            return;
        }
    }
    *out=kquant_prompt_bf16(a)|(kquant_prompt_bf16(b)<<16U);
}
// PF-2 (strix/moe_routed_merge.hpp): the pending deferred merge of the pass scratch, its stream, and the pass-owned
// copy of its route weights (the caller's weight rows are dead after the routed step; the HC step reads them later).
struct KQuantPromptDeferred {
    moe_merge::DeferredMergeSlot slot;
    hipStream_t stream=nullptr;
    float* weights=nullptr;
    std::size_t weight_bytes=0;
};
KQuantPromptDeferred& kquant_prompt_deferred(){static KQuantPromptDeferred d;return d;}
// The standalone merge of n rows (the launch enqueue_kquant_prompt makes, and the flush of a deferred one).
void kquant_prompt_merge_launch(const moe_merge::DeferredMerge& m,hipStream_t stream) {
    const auto merge=[&]<bool H32,class Dot>() {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(kquant_prompt_merge<H32,Dot>),
            dim3((m.hidden/2U+255U)/256U,m.rows),dim3(256),0,stream,
            static_cast<const Dot*>(m.rawdots),m.weights,m.weight_stride,
            static_cast<unsigned char*>(m.routed),m.routed_stride,m.hidden,m.top_k,
            m.status,m.status_or,m.csr_status);
    };
    if(m.h32){if(m.bf16_slots)merge.template operator()<true,std::uint16_t>();else merge.template operator()<true,float>();}
    else if(m.bf16_slots)merge.template operator()<false,std::uint16_t>();
    else merge.template operator()<false,float>();
    hip_check(hipGetLastError(),"K-quant prompt rows merge");
}
#include "moe_core/routed_merge_combine.inc"
// PF-2 fused combine: the pending merge and the combine's shared add in one launch (same grid as the standalone merge).
void kquant_prompt_merge_combine_launch(const moe_merge::DeferredMerge& m,const void* shared,std::uint64_t shared_stride,
    void* combined,std::uint64_t combined_stride,hipStream_t stream) {
    const auto merge=[&]<bool Zeroing,class Dot>() {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(moe_routed_merge_combine_kernel<Zeroing,Dot>),
            dim3((m.hidden/2U+255U)/256U,m.rows),dim3(256),0,stream,
            static_cast<const Dot*>(m.rawdots),m.weights,m.weight_stride,
            static_cast<const unsigned char*>(shared),shared_stride,static_cast<unsigned char*>(combined),combined_stride,
            m.hidden,m.top_k,m.status,m.status_or,m.csr_status);
    };
    // BF16 route slots are a zeroing form with or without H32 experts (strix::moe_merge::zeroing_form).
    if(m.bf16_slots)merge.template operator()<true,std::uint16_t>();
    else if(m.h32)merge.template operator()<true,float>();
    else merge.template operator()<false,float>();
    hip_check(hipGetLastError(),"K-quant prompt rows merge + combine");
}
template<class T> StridedRows<T> kquant_prompt_offset(StridedRows<T> v,unsigned r0) {
    using Byte=std::conditional_t<std::is_const_v<T>,const unsigned char,unsigned char>;
    return {reinterpret_cast<T*>(reinterpret_cast<Byte*>(v.base)+static_cast<std::uint64_t>(r0)*v.stride),v.stride};
}
}  // namespace
// Calibration tap of the routed experts (STRIX_IU4_TAP_DIR, q6p::iu4 tap; diagnostic, synchronizes): a layer whose gate
// and down tensors the loader named (HipModelResidency::prepare_moe_tap) records, per chunk, every prompt row as the
// gate / up input (FP32 of the BF16 row; one site, consumers gate and up) and the SwiGLU output h of every slot of each
// kMoeTapRowStride-th prompt row as the down input (FP32, as the plain FP16 gate / up epilogue leaves it for the down).
// The call runs the K-quant FP16 envelope in its plain schedule, never the W4A4 body.
inline constexpr unsigned kMoeTapRowStride=4U;
static bool kquant_prompt_tapped(const KQuantPromptRows& p) {
    return q6p::iu4::tap_active()&&q6p::iu4::tap_id(p.gate)!=q6p::iu4::kNoTap&&q6p::iu4::tap_id(p.down)!=q6p::iu4::kNoTap;
}
static void kquant_prompt_tap(const KQuantPromptRows& p,const PrefillRows& v,unsigned n,hipStream_t stream) {
    hip_check(hipStreamSynchronize(stream),"MoE calibration tap sync");
    const std::uint32_t gate_up[2]={q6p::iu4::tap_id(p.gate),q6p::iu4::tap_id(p.up)},down=q6p::iu4::tap_id(p.down);
    const std::size_t H=p.hidden,I=p.intermediate,K=p.top_k;
    std::vector<unsigned short> bf16(H);
    std::vector<float> x(static_cast<std::size_t>(n)*H);
    for(unsigned r=0;r<n;++r) {
        hip_check(hipMemcpy(bf16.data(),static_cast<const unsigned char*>(v.input.base)+static_cast<std::uint64_t>(r)*v.input.stride,H*2U,
            hipMemcpyDeviceToHost),"MoE calibration tap input");
        for(std::size_t k=0;k<H;++k) {
            const std::uint32_t bits=static_cast<std::uint32_t>(bf16[k])<<16U;
            std::memcpy(&x[r*H+k],&bits,4U);
        }
    }
    q6p::iu4::tap_append(std::span<const std::uint32_t>(gate_up,gate_up[1]!=q6p::iu4::kNoTap?2U:1U),p.hidden,x.data(),n);
    std::vector<float> slots(K*2U*I),h(K*I);
    for(unsigned r=0;r<n;r+=kMoeTapRowStride) {
        hip_check(hipMemcpy(slots.data(),reinterpret_cast<const unsigned char*>(v.output.base)+static_cast<std::uint64_t>(r)*v.output.stride,
            slots.size()*4U,hipMemcpyDeviceToHost),"MoE calibration tap h");
        for(std::size_t k=0;k<K;++k)std::copy_n(slots.data()+k*2U*I,I,h.data()+k*I);
        q6p::iu4::tap_append(std::span<const std::uint32_t>(&down,1U),p.intermediate,h.data(),static_cast<std::uint32_t>(K));
    }
}
// The schedule of the Q5_1 down triplet's enqueue_prefill (form 3) for a pass of `count` rows, as prefill_f16_launch reads it.
static ::strix::moe_q4k_a8::q51_prompt::Schedule kquant_prompt_q51_schedule(const KQuantPromptRows& p,unsigned count) {
    Request rq;
    rq.enabled=true;rq.input=InputKind::bf16;rq.gate_type=p.gate_type;rq.up_type=p.up_type;
    rq.shape={p.hidden,p.intermediate,p.experts,p.top_k,count};
    ::strix::moe_q4k_a8::q51_prompt::Schedule s;
    s.tune=prefill_effective_tune(rq,count,p.down_type,3);
    s.da16=prefill_da16();s.core2=prefill_core2();s.small=prefill_small();s.route_i8=false;   // the envelope never sets route I8
    s.gsq=false;s.h32=false;s.down_type=p.down_type;s.hidden=p.hidden;s.intermediate=p.intermediate;
    return s;
}
const char* kquant_prompt_q51_route_bf16_refusal(const KQuantPromptRows& p) noexcept {
    const bool h32=!p.rot_lut&&moe_core::h32::paired(p.gate_type,p.up_type,p.down_type);
    if(!p.compact_rawdots||p.rot_lut||h32||!prompt_q51_down_weights(p.gate_type,p.up_type,p.down_type))return nullptr;
    if(p.w4a4)return "the W4A4 body owns the layer (FP32 slots)";
    if(p.operand!=KQuantPromptOperand::F16Product)return "the Q5_1 down runs the FP16 product operand only";
    if(p.rows<16U)return "fewer than 16 rows";
    try {
        // Every pass runs the same schedule except the tune's batch-major bit (82 / 80, both admitted): check the first
        // pass and the smallest one a remainder can leave (16 rows).
        const unsigned first=std::min(p.rows,moe_prompt_pass::reserved_rows(p.rows,kquant_prompt_pass_rows()));
        for(const unsigned count:{first,16U}) {
            const auto s=kquant_prompt_q51_schedule(p,count);
            if(const char* why=::strix::moe_q4k_a8::q51_prompt::route_bf16_refusal(s))return why;
            if(!detail::route_bf16_plain_resources(s.tune,p.down_type))
                return "BF16 slot down resource check (residency loss, private memory or more than 192 VGPRs)";
        }
    } catch(...) {
        return "the schedule or resource query failed";
    }
    return nullptr;
}
bool kquant_prompt_supported(const KQuantPromptRows& p) noexcept {
    const bool h32=!p.rot_lut&&moe_core::h32::paired(p.gate_type,p.up_type,p.down_type);
    const Geometry g{p.hidden,p.intermediate,p.experts,p.top_k};
    // Q4_K gate/up + Q5_1 down runs the f16x Q5_1 down body (enqueue_prefill form 3): FP16 products, FP32 slot dots or
    // the plain BF16 slot image where its DA16 schedule writes it (kquant_prompt_q51_route_bf16_refusal), and a W4A4
    // image only when it owns the down too (moe_q4k_a8_contract.hpp prompt_q51_down_weights).
    const bool q51=!h32&&prompt_q51_down_weights(p.gate_type,p.up_type,p.down_type);
    if(p.rot_lut&&(p.w4a4||p.operand!=KQuantPromptOperand::F16Product||!p.rot_lut->gate.tiles||!p.rot_lut->up.tiles||
        !p.rot_lut->down.tiles||!p.rot_lut->gate.row_scale||!p.rot_lut->up.row_scale||!p.rot_lut->down.row_scale||
        !p.rot_lut->gate.tables||!p.rot_lut->up.tables||!p.rot_lut->down.tables))return false;
    const bool weights=p.rot_lut ? kquant_f16_geometry_supported(g)&&!::strix::moe_rot_lut_prompt::refusal(
            {p.hidden,p.intermediate,p.experts,p.top_k},p.rot_lut->gate.bits,p.rot_lut->up.bits,p.rot_lut->down.bits) :
        h32 ? p.intermediate<=max_rows && p.top_k<=max_top_k && kquant_f16_geometry_supported(g) :
        q51 ? prompt_envelope_supported(p.gate_type,p.up_type,p.down_type,g)&&
              (!p.compact_rawdots||kquant_prompt_q51_route_bf16_refusal(p)==nullptr)&&
              p.operand==KQuantPromptOperand::F16Product&&(!p.w4a4||p.w4a4->down_a4) :
        prompt_envelope_supported(p.gate_type,p.up_type,p.down_type,g);
    return weights&&!(h32&&p.compact_rawdots)&&p.intermediate%64U==0U&&
        p.top_k<=q51_known_rows::prefill_max_top_k&&p.rows>=16U&&p.rows%8U==0U&&p.gate&&p.up&&p.down&&
        p.input.base&&p.routes.base&&p.route_weights.base&&p.output.base&&p.input.stride>=2ULL*p.hidden&&
        p.output.stride>=2ULL*p.hidden&&p.routes.stride>=4ULL*p.top_k&&p.route_weights.stride>=4ULL*p.top_k&&
        p.input.stride%16U==0U&&p.output.stride%4U==0U&&p.route_weights.stride%4U==0U&&p.routes.stride%4U==0U&&
        reinterpret_cast<std::uintptr_t>(p.input.base)%16U==0U&&reinterpret_cast<std::uintptr_t>(p.output.base)%4U==0U;
}
// The W4A4 body of a prompt call: the class takes the geometry and its workspace covers one chunk.
static bool kquant_prompt_w4a4_ready(const KQuantPromptRows& p) noexcept {
    namespace i4=::strix::moe_core::grouped_iu4_g64;
    if(!p.w4a4)return true;
    if(!i4::supported(p.hidden,p.intermediate)||p.top_k>max_top_k||p.experts>512U)return false;
    const unsigned chunk=std::min(p.rows,moe_prompt_pass::reserved_rows(p.rows,kquant_prompt_pass_rows())),assignments=chunk*p.top_k;
    const auto& w=w4a4_scratch();
    return w.base&&std::max(i4::workspace(chunk,assignments,w4a4_max_tiles(assignments,p.experts,i4::tile_rows(1)),p.hidden,
        p.intermediate).bytes,::strix::moe_core::grouped_iu4a4_csr::workspace(chunk,assignments,p.hidden,p.intermediate).bytes)<=w.bytes;
}
static bool kquant_prompt_compact_activation(const KQuantPromptRows& p) noexcept {
    return p.operand==KQuantPromptOperand::Bf16Activation&&!p.w4a4&&!p.rot_lut&&
        !moe_core::h32::paired(p.gate_type,p.up_type,p.down_type)&&!q6p::iu4::tap_active();
}
// Packed BF16 h with the incumbent DA16 down (STRIX_PREFILL_MOE_KQUANT_BF16_ACTIVATION=2): only where every pass of the
// call takes the DA16 schedule (strix::moe_kquant_activation::da16_fits; the packed h has no plain down). A call that is
// not admitted runs the FP16 product envelope with FP32 h, whose scratch the owner reserved.
static bool kquant_prompt_bf16h(const KQuantPromptRows& p,unsigned chunk) noexcept {
    return p.operand==KQuantPromptOperand::Bf16ActivationDa16&&!p.w4a4&&!p.rot_lut&&
        !moe_core::h32::paired(p.gate_type,p.up_type,p.down_type)&&!q6p::iu4::tap_active()&&
        moe_kquant_activation::da16_fits({chunk,p.top_k,p.intermediate,prefill_da16_kquant(),da16_image_width(),da16_image_bytes()});
}
bool kquant_prompt_ready(const KQuantPromptRows& p) noexcept {
    const auto& s=kquant_prompt_scratch();
    const unsigned chunk=moe_prompt_pass::reserved_rows(p.rows,s.pass_rows);
    return kquant_prompt_w4a4_ready(p)&&kquant_prompt_supported(p)&&s.base&&s.hidden==p.hidden&&s.intermediate==p.intermediate&&s.experts==p.experts&&
        s.top_k==p.top_k&&s.pass_rows!=0U&&chunk<=s.rows&&
        kquant_prompt_layout(chunk,p.hidden,p.intermediate,p.experts,p.top_k,p.compact_rawdots,
            kquant_prompt_compact_activation(p)||kquant_prompt_bf16h(p,chunk)).bytes<=s.bytes;
}
unsigned kquant_prompt_pass_rows() {
    static const unsigned rows=moe_prompt_pass::rows_for_choice(static_cast<unsigned>(
        envcfg::choice("STRIX_MOE_PROMPT_PASS_ROWS",{"2048","4096","8192","16384","32768"},static_cast<int>(moe_prompt_pass::kDefaultChoice))));
    return rows;
}
void reserve_kquant_prompt(unsigned rows,unsigned hidden,unsigned intermediate,unsigned experts,unsigned top_k,
    bool compact_bf16,bool compact_activation) {
    if(!kquant_f16_geometry_supported({hidden,intermediate,experts,top_k})||rows<16U)
        throw std::invalid_argument("K-quant prompt rows: geometry outside the envelope contract");
    // One pass: at most kquant_prompt_pass_rows() rows plus 16 rows of slack for a joined tail.
    const unsigned pass=kquant_prompt_pass_rows();
    const unsigned chunk=moe_prompt_pass::reserved_rows(rows,pass);
    // A Q5_1 down layer of this geometry whose schedule cannot write the plain BF16 slot image runs FP32 slots (the
    // launcher clears compact_rawdots on kquant_prompt_q51_route_bf16_refusal): reserve the FP32 image for it then.
    if(compact_bf16&&prompt_q51_down_geometry({hidden,intermediate,experts,top_k})) {
        KQuantPromptRows probe;
        probe.rows=rows;probe.hidden=hidden;probe.intermediate=intermediate;probe.experts=experts;probe.top_k=top_k;
        probe.gate_type=probe.up_type=12U;probe.down_type=7U;probe.compact_rawdots=true;
        if(kquant_prompt_q51_route_bf16_refusal(probe))compact_bf16=false;
    }
    const auto layout=kquant_prompt_layout(chunk,hidden,intermediate,experts,top_k,compact_bf16,
        compact_activation&&!q6p::iu4::tap_active());
    auto& s=kquant_prompt_scratch();
    const bool same_geometry=s.hidden==hidden&&s.intermediate==intermediate&&s.experts==experts&&s.top_k==top_k;
    if(layout.bytes>s.bytes) {
        if(s.base)hip_check(hipFree(s.base),"K-quant prompt scratch free");
        s.base=nullptr;s.bytes=0;
        hip_check(hipMalloc(reinterpret_cast<void**>(&s.base),layout.bytes),"K-quant prompt scratch");
        s.bytes=layout.bytes;
    }
    // Pool rows: at least the chunk's rows (prologue image, pool_owner().rows(count)) and its chunk x top_k assignments at
    // the 10-per-row CSR capacity; the DA16 image is sized for I.
    reserve_prefill_pools(std::max(chunk,((chunk*top_k+9U)/10U+7U)/8U*8U),intermediate);
    s.rows=same_geometry?std::max(s.rows,chunk):chunk;
    s.pass_rows=pass;s.hidden=hidden;s.intermediate=intermediate;s.experts=experts;s.top_k=top_k;
}
void enqueue_kquant_prompt(const KQuantPromptRows& p,hipStream_t stream) {
    if(!kquant_prompt_ready(p))
        throw std::invalid_argument("K-quant prompt rows: not admitted or not reserved for this geometry (reserve_kquant_prompt)");
    // The passes below overwrite the scratch a pending deferred merge still reads (its owner flushes or drops it first).
    if(kquant_prompt_deferred().slot.pending())
        throw std::logic_error("K-quant prompt rows: a deferred merge is still pending");
    auto& s=kquant_prompt_scratch();
    const bool rot_lut=p.rot_lut!=nullptr;  // the pack evaluation: its own tiles on the envelope's pass, CSR and merge
    const bool h32=!rot_lut&&moe_core::h32::paired(p.gate_type,p.up_type,p.down_type);
    const bool code_operand=!rot_lut&&!h32&&!p.w4a4&&p.operand==KQuantPromptOperand::Bf16CodeScale;   // H32 and the W4A4 body keep their own arithmetic
    const bool tap=!rot_lut&&kquant_prompt_tapped(p);
    const bool compact_activation=kquant_prompt_compact_activation(p);
    const bool bf16h=kquant_prompt_bf16h(p,moe_prompt_pass::reserved_rows(p.rows,s.pass_rows));
    if(rot_lut) {
        static const bool witness=[] {
            std::fprintf(stderr,"MoE prompt rows: moe-rotlut-f16-prompt-v1, grouped FP16 WMMA from the rot-lut pack (unqualified)\n");
            return true;
        }();
        (void)witness;
    } else if(compact_activation) {
        static const bool witness=[] {
            std::fprintf(stderr,"MoE prompt rows: moe-kquant-bf16-activation-v1 (TURBO, unqualified)\n");
            return true;
        }();
        (void)witness;
    } else if(bf16h) {
        static const bool witness=[] {
            std::fprintf(stderr,"MoE prompt rows: moe-kquant-bf16-activation-da16-v2 (TURBO, unqualified)\n");
            return true;
        }();
        (void)witness;
    } else if(p.operand==KQuantPromptOperand::Bf16ActivationDa16) {
        static const bool witness=[] {
            strix::profile::record_decline({"moe_kquant_bf16_activation","2","0",strix::profile::DeclineOrigin::backend,{},
                "the call has no DA16 schedule (image not reserved, STRIX_QPF2K_MOE_DA16=0, H32, W4A4 or calibration tap): "
                "grouped FP16 WMMA K-quant envelope with FP32 SwiGLU rows"},std::cerr);
            return true;
        }();
        (void)witness;
    } else if(h32) {
        static const bool witness=[]{
            std::fprintf(stderr,"MoE prompt rows: grouped FP16 WMMA H32 IQ4_NL (unqualified)\n");return true;}();
        (void)witness;
    } else if(code_operand) {
        static std::atomic<unsigned> witnessed{0U};
        const unsigned bit=p.compact_rawdots?2U:1U;
        if(!(witnessed.fetch_or(bit,std::memory_order_relaxed)&bit))
            std::fprintf(stderr,"MoE prompt rows: grouped BF16 code WMMA K-quant envelope, %s slot image (FAST, unqualified)\n",
                p.compact_rawdots?"BF16":"FP32");
    } else if(p.compact_rawdots) {
        static const bool witness=[] {
            std::fprintf(stderr,"MoE prompt rows: grouped FP16 WMMA K-quant envelope, BF16 slot image (FAST, unqualified)\n");
            return true;
        }();
        (void)witness;
    } else {
        static const bool witness=[] {
            std::fprintf(stderr,"MoE prompt rows: grouped FP16 WMMA K-quant envelope (FAST, unqualified)\n");
            return true;
        }();
        (void)witness;
    }
    Request rq;
    rq.enabled=true;
    rq.input=InputKind::bf16;
    rq.gate_type=p.gate_type;
    rq.up_type=p.up_type;
    for(unsigned r0=0;r0<p.rows;) {
        // Passes of kquant_prompt_pass_rows() rows; a remainder under 16 rows joins this pass (16 rows of slack).
        const unsigned n=moe_prompt_pass::next_pass(p.rows-r0,s.pass_rows);
        if(n>s.rows)throw std::invalid_argument("K-quant prompt rows: chunk exceeds the reserved rows");
        const auto l=kquant_prompt_layout(n,p.hidden,p.intermediate,p.experts,p.top_k,p.compact_rawdots,compact_activation||bf16h);
        if(l.bytes>s.bytes)throw std::invalid_argument("K-quant prompt rows: chunk exceeds the reserved scratch");
        const std::uint64_t H=p.hidden,I=p.intermediate,K=p.top_k;
        const auto at=[&](std::size_t off){return s.base+off;};
        rq.shape={p.hidden,p.intermediate,p.experts,p.top_k,n};
        PrefillRows v;
        v.input=kquant_prompt_offset(p.input,r0);
        v.routes=kquant_prompt_offset(p.routes,r0);
        v.route_weights=kquant_prompt_offset(p.route_weights,r0);
        v.codes={reinterpret_cast<signed char*>(at(l.codes)),H};
        v.deltas={reinterpret_cast<float*>(at(l.deltas)),H/32U*4U};
        v.sums={reinterpret_cast<int*>(at(l.sums)),H/32U*4U};
        v.status={reinterpret_cast<unsigned*>(at(l.status)),256U};
        static const bool store_code_bf16 = strix::envcfg::flag("STRIX_PREFILL_MOE_BF16_CODE_ACTIVATION", false,
                                                                   strix::EnvFlagMatch::exact);
        v.code_activation_bf16 = compact_activation || bf16h || (code_operand && store_code_bf16);
        v.output={reinterpret_cast<float*>(at(l.output)),K*I*(v.code_activation_bf16 ? 2U : 8U)};
        v.clear={reinterpret_cast<float*>(at(l.clear)),H*4U};
        v.down_codes={reinterpret_cast<signed char*>(at(l.down_codes)),K*I};
        v.down_deltas={reinterpret_cast<float*>(at(l.down_deltas)),K*I/32U*4U};
        v.down_sums={reinterpret_cast<int*>(at(l.down_sums)),K*I/32U*4U};
        v.route_bf16=p.compact_rawdots;
        // Q5_1 down triplet: the mi DA16 down writes the image without the certificate (kquant_prompt_supported admitted it).
        v.route_bf16_plain=v.route_bf16&&!rot_lut&&!h32&&prompt_q51_down_weights(p.gate_type,p.up_type,p.down_type);
        v.rawdots={reinterpret_cast<float*>(at(l.rawdots)),strix::moe_route_row_bytes(p.hidden,p.top_k,v.route_bf16)};
        const auto lay=q51_known_rows::scratch_layout(n,p.experts,p.top_k,true);
        const auto csr=[&](std::uint64_t off){return reinterpret_cast<unsigned*>(at(l.csr+off));};
        v.csr={csr(lay.header),csr(lay.offsets),csr(lay.touched),csr(lay.rows),csr(lay.slots),csr(lay.batch_experts),
            csr(lay.batch_begins)};
        // p.w4a4: kquant_prompt_ready checked the class and its workspace; otherwise the K-quant FP16 envelope.
        prefill_tap_plain()=tap;
        try {
            const int form=compact_activation?kquant_bf16_activation_form:bf16h?kquant_bf16_activation_da16_form:
                code_operand?kquant_bf16_code_form:3;
            // The clear rows are never read on these passes (moe_prompt_pass::prologue_clear_words): no zero fill.
            const unsigned clear_words=moe_prompt_pass::prologue_clear_words(p.hidden,p.down_type,rot_lut);
            if(rot_lut)detail::enqueue_prefill_rot_lut(rq,v,n,clear_words,*p.rot_lut,stream);
            else enqueue_prefill(rq,v,n,clear_words,p.gate,p.up,p.down_type,p.down,stream,form,{},tap?nullptr:p.w4a4);
        }
        catch(...) { prefill_tap_plain()=false; throw; }
        prefill_tap_plain()=false;
        if(tap)kquant_prompt_tap(p,v,n,stream);
        const auto out=kquant_prompt_offset(p.output,r0);
        moe_merge::DeferredMerge m;
        m.rawdots=v.rawdots.base;m.weights=v.route_weights.base;m.weight_stride=v.route_weights.stride;
        m.status=static_cast<const unsigned*>(v.status.base);m.csr_status=v.csr.summary;m.status_or=p.status_or;
        m.routed=out.base;m.routed_stride=out.stride;m.rows=n;m.top_k=p.top_k;m.hidden=p.hidden;
        m.bf16_slots=v.route_bf16;m.h32=h32;
        // PF-2: an armed one-pass step leaves the merge to the folded HC inject + norm step (same slots, weights,
        // statuses and arithmetic; strix/moe_routed_merge.hpp). The weights move to a pass-owned copy first.
        if(moe_merge::defer_admitted(kquant_prompt_fused_inject_enabled(),p.defer_merge,n,p.rows,p.top_k,p.hidden)) {
            auto& d=kquant_prompt_deferred();
            const std::size_t pitch=std::size_t{p.top_k}*sizeof(float),bytes=pitch*n;
            if(d.weight_bytes<bytes) {
                if(d.weights) {
                    hip_check(hipStreamSynchronize(d.stream),"drain K-quant deferred merge weights");
                    hip_check(hipFree(d.weights),"K-quant deferred merge weights free");
                }
                d.weights=nullptr;d.weight_bytes=0;
                hip_check(hipMalloc(reinterpret_cast<void**>(&d.weights),bytes),"K-quant deferred merge weights");
                d.weight_bytes=bytes;
            }
            hip_check(hipMemcpy2DAsync(d.weights,pitch,v.route_weights.base,v.route_weights.stride,pitch,n,
                hipMemcpyDeviceToDevice,stream),"K-quant deferred merge weights copy");
            m.weights=d.weights;m.weight_stride=pitch;
            if(!d.slot.defer(m))throw std::logic_error("K-quant prompt rows: a deferred merge is still pending");
            d.stream=stream;
            return;
        }
        kquant_prompt_merge_launch(m,stream);
        r0+=n;
    }
}
bool kquant_prompt_fused_inject_enabled() {
    static const bool on=strix::envcfg::flag("STRIX_QPF2K_MOE_FUSED_INJECT",true,strix::EnvFlagMatch::exact);
    return on;
}
const moe_merge::DeferredMerge* kquant_prompt_deferred_merge() noexcept {return kquant_prompt_deferred().slot.pending();}
bool kquant_prompt_deferred_merge_fused() noexcept {return kquant_prompt_deferred().slot.fused();}
bool kquant_prompt_drop_deferred_merge() noexcept {return kquant_prompt_deferred().slot.drop();}
const char* kquant_prompt_combine_deferred_merge(const void* shared,std::uint64_t shared_stride,const void* routed,
    std::uint64_t routed_stride,void* combined,std::uint64_t combined_stride,unsigned rows) {
    auto& d=kquant_prompt_deferred();
    const auto* m=d.slot.pending();
    if(!m)return "no merge is pending";
    if(!shared||!combined)return "combine views missing";
    if(!moe_merge::combine_matches(*m,routed,routed_stride,rows,m->hidden))return "the combine does not read the deferred routed view";
    const auto at=[](const void* x){return reinterpret_cast<std::uintptr_t>(x);};
    // The kernel reads and writes BF16 pairs as 32-bit words.
    if(at(shared)%4U||shared_stride%4U||at(combined)%4U||combined_stride%4U)return "combine rows are not 4-byte aligned";
    const std::uint64_t row=std::uint64_t{m->hidden}*2U,last=rows-1U;
    if(shared_stride<row||combined_stride<row)return "combine row stride is below the row";
    struct Extent{std::uintptr_t low,high;};
    const auto extent=[&](const void* base,std::uint64_t stride,std::uint64_t bytes){return Extent{at(base),at(base)+last*stride+bytes};};
    const auto overlap=[](Extent x,Extent y){return x.low<y.high&&y.low<x.high;};
    const Extent out=extent(combined,combined_stride,row),in=extent(shared,shared_stride,row);
    // The combined row may replace its own shared row exactly (each pair is loaded before its store); the routed row is
    // not an operand any more, so a combined row over it is free. The merge operands are pass-owned allocations.
    if(overlap(out,in)&&!(at(combined)==at(shared)&&combined_stride==shared_stride))return "combined rows alias the shared rows";
    const std::uint64_t slot_row=std::uint64_t{m->top_k}*m->hidden*(m->bf16_slots?2U:4U);
    if(overlap(out,extent(m->rawdots,slot_row,slot_row))||
       overlap(out,extent(m->weights,m->weight_stride,std::uint64_t{m->top_k}*sizeof(float)))||
       overlap(out,extent(m->status,moe_merge::status_words_per_row*sizeof(unsigned),sizeof(unsigned))))
        return "combined rows alias the merge operands";
    kquant_prompt_merge_combine_launch(*m,shared,shared_stride,combined,combined_stride,d.stream);
    (void)d.slot.combined();
    return nullptr;
}
bool kquant_prompt_flush_deferred_merge() {
    auto& d=kquant_prompt_deferred();
    const auto* m=d.slot.flush();
    if(!m)return false;
    kquant_prompt_merge_launch(*m,d.stream);
    return true;
}
#endif
} // namespace strix::moe_q4k_a8::known_rows
#undef STRIX_KR_PREFILL_TAIL_LOCALS
#undef STRIX_MOE_PREFILL_SHARED_STATE
#undef STRIX_KR_PART
