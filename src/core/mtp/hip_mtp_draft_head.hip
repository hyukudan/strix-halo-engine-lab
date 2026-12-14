#include "strix/env_flags.hpp"
#include "core/mtp/hip_mtp_draft_selector.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_wave32_dpp.hpp"
#include "strix/spec/mtp/hip_mtp_draft_head.hpp"
#include "strix/spec/mtp/selector_exchange.hpp"
#include "strix/core/mtp_draft_launchers.hpp"
#include "strix/spec/mtp/cohort_round_draft_batch.hpp"
#include "strix/spec/mtp/hip_mtp_stage_gate.hpp"
#include "strix/q8_0_rule.hpp"
#include "strix/hip_ggml_weight_formats.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/weight/host_lowbit.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <span>
#include <string>
#include <string_view>
#include "strix/levers.hpp"

namespace strix {
namespace {
using mtp_draft_selector::threads;
using mtp_draft_selector::max_slots;
using mtp_draft_selector::Partial;
using mtp_draft_selector::Reply;
// Members of one batched head launch (the kernel argument arrays below). launch_rows accepts up to
// hip_mtp_draft_head_max_batch members and runs them as consecutive strips of this size.
constexpr std::uint32_t strip_batch=hip_mtp_draft_head_strip_size;
// sum: sum of exp(logit - value) over the finite rows of the partial (softmax denominator at its max).
// Armed cut of one chain: `halt` is the device copy of Reply::cut; head and argmax launches of the
// chain exit at entry once it is set (a previous launch of the stream stored it). Disarmed: halt == nullptr.
__device__ __forceinline__ bool draft_halted(const std::uint32_t* halt) {return mtp_stage_halted(halt);}
__global__ void reset_scheduled_cut(std::uint32_t* halt,spec::MtpDraftSchedule* device,
    spec::MtpDraftSchedule schedule) {
    *halt=0U;
    *device=schedule;
}
void require(bool ok,const char* message) {if(!ok) throw std::invalid_argument(message);}
using strix::hip_check;
__global__ __launch_bounds__(threads) void draft_gather_rows(const std::uint8_t* head,const std::uint32_t* ids,
    std::uint32_t first,std::uint32_t count,std::uint32_t row_bytes,std::uint8_t* compact) {
    const auto row=first+blockIdx.x;if(blockIdx.x>=count) return;
    const auto* source=head+static_cast<std::uint64_t>(ids[row])*row_bytes;
    auto* target=compact+static_cast<std::uint64_t>(row)*row_bytes;
    for(std::uint32_t i=threadIdx.x;i<row_bytes;i+=threads) target[i]=source[i];
}
// BF16 block -> Q8_0 block (strix::q8_0 rule).
__device__ __forceinline__ void bf16_block_q8(const std::uint16_t* source,std::uint8_t* target) {
    float v[32];
    for(unsigned i=0;i<32;++i) v[i]=strix::q8_0::bf16_value(source[i]);
    const auto g=strix::q8_0::quantize_group(v);
    *reinterpret_cast<__half*>(target)=__float2half_rn(g.d);
    for(unsigned i=0;i<32;++i) target[2+i]=static_cast<std::uint8_t>(g.q[i]);
}
// BF16 row -> Q8_0 row, one thread per 32-block.
__global__ __launch_bounds__(threads) void draft_gather_rows_bf16(const std::uint16_t* head,const std::uint32_t* ids,
    std::uint32_t first,std::uint32_t count,std::uint32_t blocks,std::uint8_t* compact) {
    const auto row=first+blockIdx.x;if(blockIdx.x>=count) return;
    for(std::uint32_t b=threadIdx.x;b<blocks;b+=threads)
        bf16_block_q8(head+(static_cast<std::uint64_t>(ids[row])*blocks+b)*32U,compact+(static_cast<std::uint64_t>(row)*blocks+b)*34U);
}
// GGUF K-quant / IQ4_NL block -> Q8_0 block: the shared per-element decoder (hip_ggml::element, the values the
// target's own kernels decode), then the strix::q8_0 rule as for a BF16 source.
template<std::uint32_t Type>
__device__ __forceinline__ void ggml_block_q8(const std::uint8_t* head,std::uint32_t hidden,std::uint32_t row,std::uint32_t block,
    std::uint8_t* target) {
    float v[32];
    for(unsigned i=0;i<32;++i) v[i]=strix::hip_ggml::element<Type>(head,hidden,row,block*32U+i);
    const auto g=strix::q8_0::quantize_group(v);
    *reinterpret_cast<__half*>(target)=__float2half_rn(g.d);
    for(unsigned i=0;i<32;++i) target[2+i]=static_cast<std::uint8_t>(g.q[i]);
}
// GGUF K-quant / IQ4_NL row -> Q8_0 row, one thread per 32-block.
template<std::uint32_t Type>
__global__ __launch_bounds__(threads) void draft_gather_rows_ggml(const std::uint8_t* head,const std::uint32_t* ids,
    std::uint32_t first,std::uint32_t count,std::uint32_t blocks,std::uint8_t* compact) {
    const auto row=first+blockIdx.x;if(blockIdx.x>=count) return;
    for(std::uint32_t b=threadIdx.x;b<blocks;b+=threads)
        ggml_block_q8<Type>(head,blocks*32U,ids[row],b,compact+(static_cast<std::uint64_t>(row)*blocks+b)*34U);
}
// Q8_0 row -> Q4_0 row, one thread per 32-block: d=signed max/-8, q=clamp(v/d+8.5),
// low nibbles hold elements 0..15 and high nibbles 16..31. A BF16 or GGUF source passes through its Q8_0 block first
// (the values a Q8_0 copy of it holds).
template<HipMtpDraftHeadSource Source,std::uint32_t Type=0U>
__global__ __launch_bounds__(threads) void draft_gather_rows_q4(const std::uint8_t* head,const std::uint32_t* ids,
    std::uint32_t first,std::uint32_t count,std::uint32_t blocks,std::uint8_t* compact) {
    const auto row=first+blockIdx.x;if(blockIdx.x>=count) return;
    for(std::uint32_t b=threadIdx.x;b<blocks;b+=threads) {
        const std::uint8_t* source=nullptr;std::uint8_t q8[34];
        if constexpr(Source==HipMtpDraftHeadSource::bf16) {
            bf16_block_q8(reinterpret_cast<const std::uint16_t*>(head)+(static_cast<std::uint64_t>(ids[row])*blocks+b)*32U,q8);
            source=q8;
        } else if constexpr(Source==HipMtpDraftHeadSource::ggml) {
            ggml_block_q8<Type>(head,blocks*32U,ids[row],b,q8);
            source=q8;
        } else source=head+(static_cast<std::uint64_t>(ids[row])*blocks+b)*34U;
        auto* target=compact+(static_cast<std::uint64_t>(row)*blocks+b)*18U;
        const float scale=__half2float(*reinterpret_cast<const __half*>(source));
        float values[32],max=0.0F,amax=0.0F;
        for(unsigned i=0;i<32;++i) {
            values[i]=scale*static_cast<float>(static_cast<std::int8_t>(source[2+i]));
            if(fabsf(values[i])>amax) {amax=fabsf(values[i]);max=values[i];}
        }
        const float d=max/-8.0F,inverse=d!=0.0F?1.0F/d:0.0F;
        *reinterpret_cast<__half*>(target)=__float2half(d);
        for(unsigned j=0;j<16;++j) {
            const auto lo=static_cast<unsigned>(fminf(15.0F,values[j]*inverse+8.5F));
            const auto hi=static_cast<unsigned>(fminf(15.0F,values[j+16]*inverse+8.5F));
            target[2+j]=static_cast<std::uint8_t>(lo|(hi<<4U));
        }
    }
}
// FP32 hidden -> BF16 (round to nearest even; finite inputs), the head kernels' input format.
__global__ __launch_bounds__(threads) void draft_hidden_bf16(const float* hidden,std::uint32_t n,std::uint16_t* out) {
    for(std::uint32_t i=blockIdx.x*threads+threadIdx.x;i<n;i+=gridDim.x*threads) {
        const unsigned u=__float_as_uint(hidden[i]);
        out[i]=static_cast<std::uint16_t>((u+0x7FFFU+((u>>16U)&1U))>>16U);
    }
}
// Wave per row over Q4_0 rows; lanes own whole 32-blocks, then a wave tree.
__global__ __launch_bounds__(256) void draft_q4_head(const std::uint16_t* hidden,const std::uint8_t* rows,
    std::uint32_t blocks,std::uint32_t count,float* logits,const std::uint32_t* halt) {
    const auto lane=threadIdx.x%32U,row=blockIdx.x*8U+threadIdx.x/32U;
    if(row>=count || draft_halted(halt)) return;
    const auto* q=rows+static_cast<std::uint64_t>(row)*blocks*18U;
    float sum=0.0F;
    for(std::uint32_t b=lane;b<blocks;b+=32U) {
        const auto* block=q+b*18U;const auto* x=hidden+b*32U;
        float local=0.0F;
        for(unsigned j=0;j<16;++j) {
            const unsigned v=block[2+j];
            local=fmaf(static_cast<float>(static_cast<int>(v&15U)-8),__uint_as_float(static_cast<unsigned>(x[j])<<16U),local);
            local=fmaf(static_cast<float>(static_cast<int>(v>>4U)-8),__uint_as_float(static_cast<unsigned>(x[j+16])<<16U),local);
        }
        sum=fmaf(__half2float(*reinterpret_cast<const __half*>(block)),local,sum);
    }
    for(unsigned d=16;d;d>>=1U) sum+=strix::hip_wave32_dpp::xor32(sum, d);
    if(!lane) logits[row]=sum;
}
// draft_q4_head's body for the draft batch's own-row (tail) kernel; the one-token kernel above stays as it was.
__device__ __forceinline__ void draft_q4_head_body(const std::uint16_t* hidden,const std::uint8_t* rows,
    std::uint32_t blocks,std::uint32_t count,float* logits,std::uint32_t row) {
    const auto lane=threadIdx.x%32U;
    if(row>=count) return;
    const auto* q=rows+static_cast<std::uint64_t>(row)*blocks*18U;
    float sum=0.0F;
    for(std::uint32_t b=lane;b<blocks;b+=32U) {
        const auto* block=q+b*18U;const auto* x=hidden+b*32U;
        float local=0.0F;
        for(unsigned j=0;j<16;++j) {
            const unsigned v=block[2+j];
            local=fmaf(static_cast<float>(static_cast<int>(v&15U)-8),__uint_as_float(static_cast<unsigned>(x[j])<<16U),local);
            local=fmaf(static_cast<float>(static_cast<int>(v>>4U)-8),__uint_as_float(static_cast<unsigned>(x[j+16])<<16U),local);
        }
        sum=fmaf(__half2float(*reinterpret_cast<const __half*>(block)),local,sum);
    }
    for(unsigned d=16;d;d>>=1U) sum+=strix::hip_wave32_dpp::xor32(sum, d);
    if(!lane) logits[row]=sum;
}
// Draft batch. Rows [0, shared) hold the same ids in every session's compact copy (one gather rule from one
// Q8 head, so the same bytes): one wave reads each such row once and runs every session's unchanged chain
// on it (per session the same blocks per lane, the same code order, the same local/scale FMAs and tree as
// draft_q4_head), writing that session's logits[row]. Rows [shared, rows_t) of session t run the one-token
// body on its own copy (blockIdx.y = session).
struct DraftHeadRows {
    const std::uint16_t* hidden[strip_batch];
    const std::uint8_t* compact[strip_batch];
    float* logits[strip_batch];
    std::uint32_t rows[strip_batch];
    const std::uint32_t* ids[strip_batch];
    Partial* partials[strip_batch];
    std::uint32_t* slots[strip_batch];
    Reply* reply[strip_batch];
    std::uint32_t* done[strip_batch];
    std::uint32_t* halt[strip_batch];
    const spec::MtpDraftSchedule* schedule[strip_batch];
    spec::MtpDraftCut cut[strip_batch];
};
template<unsigned Count>
__global__ __launch_bounds__(256) void draft_q4_head_shared(DraftHeadRows h,std::uint32_t blocks,std::uint32_t shared) {
    const auto lane=threadIdx.x%32U,row=blockIdx.x*8U+threadIdx.x/32U;
    if(row>=shared) return;
    // Rows shared by every session: skipped only when every session's chain has cut.
    bool live=false;
#pragma unroll
    for(unsigned t=0;t<Count;++t) live=live || !draft_halted(h.halt[t]);
    if(!live) return;
    const auto* q=h.compact[0]+static_cast<std::uint64_t>(row)*blocks*18U;
    float sum[Count];
#pragma unroll
    for(unsigned t=0;t<Count;++t) sum[t]=0.0F;
    for(std::uint32_t b=lane;b<blocks;b+=32U) {
        const auto* block=q+b*18U;
        float lo[16],hi[16];
#pragma unroll
        for(unsigned j=0;j<16;++j) {
            const unsigned v=block[2+j];
            lo[j]=static_cast<float>(static_cast<int>(v&15U)-8);hi[j]=static_cast<float>(static_cast<int>(v>>4U)-8);
        }
        const float scale=__half2float(*reinterpret_cast<const __half*>(block));
#pragma unroll
        for(unsigned t=0;t<Count;++t) {
            const auto* x=h.hidden[t]+b*32U;
            float local=0.0F;
#pragma unroll
            for(unsigned j=0;j<16;++j) {
                local=fmaf(lo[j],__uint_as_float(static_cast<unsigned>(x[j])<<16U),local);
                local=fmaf(hi[j],__uint_as_float(static_cast<unsigned>(x[j+16])<<16U),local);
            }
            sum[t]=fmaf(scale,local,sum[t]);
        }
    }
#pragma unroll
    for(unsigned t=0;t<Count;++t) for(unsigned d=16;d;d>>=1U) sum[t]+=strix::hip_wave32_dpp::xor32(sum[t], d);
    if(lane) return;
#pragma unroll
    for(unsigned t=0;t<Count;++t) h.logits[t][row]=sum[t];
}
__global__ __launch_bounds__(256) void draft_q4_head_tails(DraftHeadRows h,std::uint32_t blocks,std::uint32_t shared) {
    const auto t=blockIdx.y;
    if(draft_halted(h.halt[t])) return;
    draft_q4_head_body(h.hidden[t],h.compact[t],blocks,h.rows[t],h.logits[t],shared+blockIdx.x*8U+threadIdx.x/32U);
}
template<bool Second> __device__ __forceinline__ void draft_argmax_body(const float* logits,const std::uint32_t* ids,
    std::uint32_t rows,Partial* partials,std::uint32_t* done,std::uint32_t step,std::uint32_t* slots,Reply* reply,
    std::uint32_t* halt,const spec::MtpDraftCut& cut,const spec::MtpDraftSchedule* schedule) {
    if(draft_halted(halt)) return;
    const auto index=static_cast<std::uint64_t>(blockIdx.x)*threads+threadIdx.x;
    mtp_draft_selector::reduce<Second>(index<rows?logits[index]:0.0F,ids,rows,partials,done,step,slots,reply,halt,cut,schedule);
}
template<bool Second> __global__ __launch_bounds__(threads) void draft_argmax(const float* logits,const std::uint32_t* ids,
    std::uint32_t rows,Partial* partials,std::uint32_t* done,std::uint32_t step,std::uint32_t* slots,Reply* reply,
    std::uint32_t* halt,spec::MtpDraftCut cut,const spec::MtpDraftSchedule* schedule) {
    draft_argmax_body<Second>(logits,ids,rows,partials,done,step,slots,reply,halt,cut,schedule);
}
template<bool Second> __global__ __launch_bounds__(threads) void draft_selector_partials(
    const float* logits, const unsigned* ids, unsigned count, uint4* packet) {
    const auto i = blockIdx.x * threads + threadIdx.x;
    const auto value = mtp_draft_selector::selector_block<Second>(i < count ? logits[i] : 0.0F, ids, count);
    if (!threadIdx.x) reinterpret_cast<Partial*>(packet + 1)[blockIdx.x] = value;
}

template<bool Second> __global__ __launch_bounds__(threads) void draft_selector_finish(
    const uint4* left, const uint4* right, unsigned* traps, unsigned split, unsigned count,
    unsigned step, unsigned* slots, Reply* reply) {
    static_assert(sizeof(uint4) == spec::MtpSelectorSplit::stamp_bytes);
    const uint4 a = *left, b = *right;
    // Only a protocol mismatch poisons the fold. A draft hidden digest that differs between the ranks' replicated
    // trunks still folds the same exchanged partials on both ranks (same token and probability everywhere): it is
    // counted for the receipt and the proposal stands, verified by the target like every other.
    const bool drift = spec::mtp_selector_protocol_drift(a, b);
    if (!threadIdx.x) {
        if (drift) {
            atomicAdd(traps + spec::mtp_selector_protocol_trap, 1U);
            reply->drift |= 1U << step; // published by the finish body's system fence before `completed`
        } else if (spec::mtp_selector_hidden_drift(a, b)) atomicAdd(traps + spec::mtp_selector_hidden_trap, 1U);
    }
    const spec::MtpOrderedParts<Partial> all{reinterpret_cast<const Partial*>(left + 1),
        reinterpret_cast<const Partial*>(right + 1), split, drift};
    mtp_draft_selector::draft_argmax_finish_body<Second>(all, count, step, slots, reply, nullptr, {}, nullptr);
}

template<bool Second> __global__ __launch_bounds__(threads) void draft_argmax_rows(DraftHeadRows h,std::uint32_t step) {
    const auto t=blockIdx.y;
    if(blockIdx.x>=(h.rows[t]-1U)/threads+1U) return;
    draft_argmax_body<Second>(h.logits[t],h.ids[t],h.rows[t],h.partials[t],h.done[t],step,h.slots[t],h.reply[t],h.halt[t],h.cut[t],h.schedule[t]);
}
} // namespace

struct HipMtpDraftHead::Impl {
    HipMtpDraftHeadConfig config;
    unsigned selector_ids = 2166136261U;
    const std::uint8_t* head=nullptr;
    std::uint32_t row_bytes=0,capacity=0,rows=0,base_rows=0,context_rows=0,context_dropped=0;
    std::vector<std::uint8_t> seen;
    std::uint8_t* compact=nullptr;
    std::shared_ptr<const q6p::iu4::Tensor> iu4;
    std::uint32_t* ids=nullptr;
    std::uint32_t* host_ids=nullptr;
    std::uint16_t* hidden16=nullptr; // [hidden] BF16 copy of an FP32 hidden (launch(const float*))
    float* logits=nullptr;
    Partial* partials=nullptr;
    std::uint32_t* done=nullptr; // argmax ticket: the last block to finish folds the partials
    std::uint32_t* halt=nullptr; // device cut word of the armed chain (arm_cut)
    spec::MtpDraftCut cut{};
    spec::MtpDraftSchedule* schedule=nullptr;
    const spec::MtpDraftSchedule* armed_schedule() const {
        return (cut.flags & spec::MtpDraftCut::schedule) ? schedule : nullptr;
    }
    std::uint32_t* armed_halt() const {return cut.armed()?halt:nullptr;}
    std::uint32_t* slots=nullptr;
    Reply* reply=nullptr;
    Reply* device_reply=nullptr;
    float* runner_logits=nullptr; // pinned [max_slots][capacity] when the runner-up diagnostic is on
    std::uint32_t runner_rows[max_slots]{};
    hipStream_t stream=nullptr;
    ~Impl() {
        if(stream) (void)hipStreamSynchronize(stream);
        for(void* p:{static_cast<void*>(compact),static_cast<void*>(ids),static_cast<void*>(hidden16),static_cast<void*>(logits),
                     static_cast<void*>(partials),static_cast<void*>(done),static_cast<void*>(slots),static_cast<void*>(halt),static_cast<void*>(schedule)}) if(p) (void)hipFree(p);
        if(host_ids) (void)hipHostFree(host_ids);
        if(reply) (void)hipHostFree(reply);
        if(runner_logits) (void)hipHostFree(runner_logits);
    }
    template<class T> T* device(std::uint64_t count) {
        void* p=nullptr;hip_check(hipMalloc(&p,static_cast<std::size_t>(count*sizeof(T))),"MTP draft head allocation");return static_cast<T*>(p);
    }
    // Appends unseen ids to the append-only pinned list, then gathers the new rows.
    std::uint32_t admit(std::span<const std::uint32_t> tokens,std::uint32_t limit) {
        const auto first=rows;std::uint32_t added=0;
        for(const auto token:tokens) {
            if(token>=config.vocab_size || seen[token]) continue;
            if(added>=limit || rows>=capacity) {++context_dropped;continue;}
            seen[token]=1U;host_ids[rows++]=token;++added;
            if (config.selector) {
                for (unsigned shift = 0; shift < 32U; shift += 8U)
                    selector_ids = (selector_ids ^ ((token >> shift) & 255U)) * 16777619U;
            }
        }
        if(rows==first) return 0;
        hip_check(hipMemcpyAsync(ids+first,host_ids+first,(rows-first)*sizeof(std::uint32_t),hipMemcpyHostToDevice,stream),"MTP draft ids upload");
        const bool bf16=config.source==HipMtpDraftHeadSource::bf16;
        if(config.source==HipMtpDraftHeadSource::ggml) {
            auto launch=[&]<std::uint32_t Type>() {
                if(config.q4) hipLaunchKernelGGL(HIP_KERNEL_NAME(draft_gather_rows_q4<HipMtpDraftHeadSource::ggml,Type>),dim3(rows-first),
                    dim3(threads),0,stream,head,ids,first,rows-first,config.hidden_size/32U,compact);
                else hipLaunchKernelGGL(HIP_KERNEL_NAME(draft_gather_rows_ggml<Type>),dim3(rows-first),dim3(threads),0,stream,head,
                    ids,first,rows-first,config.hidden_size/32U,compact);
            };
            switch(config.source_type) {
            case strix::hip_ggml::type_q4_k:launch.template operator()<strix::hip_ggml::type_q4_k>();break;
            case strix::hip_ggml::type_q5_k:launch.template operator()<strix::hip_ggml::type_q5_k>();break;
            case strix::hip_ggml::type_q6_k:launch.template operator()<strix::hip_ggml::type_q6_k>();break;
            case strix::hip_ggml::type_iq4_nl:launch.template operator()<strix::hip_ggml::type_iq4_nl>();break;
            default:throw std::invalid_argument("MTP draft head GGUF source type is not gathered");
            }
        } else if(config.q4 && bf16) hipLaunchKernelGGL(HIP_KERNEL_NAME(draft_gather_rows_q4<HipMtpDraftHeadSource::bf16>),dim3(rows-first),dim3(threads),0,
            stream,head,ids,first,rows-first,config.hidden_size/32U,compact);
        else if(config.q4) hipLaunchKernelGGL(HIP_KERNEL_NAME(draft_gather_rows_q4<HipMtpDraftHeadSource::q8_0>),dim3(rows-first),dim3(threads),0,
            stream,head,ids,first,rows-first,config.hidden_size/32U,compact);
        else if(bf16) hipLaunchKernelGGL(draft_gather_rows_bf16,dim3(rows-first),dim3(threads),0,stream,reinterpret_cast<const std::uint16_t*>(head),
            ids,first,rows-first,config.hidden_size/32U,compact);
        else hipLaunchKernelGGL(draft_gather_rows,dim3(rows-first),dim3(threads),0,stream,iu4?iu4->base:head,
            ids,first,rows-first,row_bytes,compact);
        hip_check(hipGetLastError(),"MTP draft row gather");
        return added;
    }
};
HipMtpDraftHead::HipMtpDraftHead(const void* head,HipMtpDraftHeadConfig config,void* stream):impl_(std::make_unique<Impl>()) {
    auto& p=*impl_;
    require(head && stream && config.hidden_size && config.hidden_size%32U==0U && config.hidden_size<=10240U &&
        config.vocab_size && config.max_depth && config.max_depth<=max_slots,"MTP draft head geometry is invalid");
    require(!config.selector || (!config.full && config.iu4 == HipMtpDraftHeadIu4::off),
        "paired MTP selector requires a compact Q8_0 or Q4_0 head");
    p.head=static_cast<const std::uint8_t*>(head);p.stream=static_cast<hipStream_t>(stream);
    p.row_bytes=config.hidden_size/32U*34U;
    require(config.source!=HipMtpDraftHeadSource::ggml || (hip_mtp_draft_head_ggml_type(config.source_type) &&
        config.hidden_size%strix::hip_ggml::geometry(config.source_type).elements==0U),
        "MTP draft head GGUF source needs a gathered type (Q4_K/Q5_K/Q6_K/IQ4_NL) whose blocks tile the hidden width");
    if(config.iu4!=HipMtpDraftHeadIu4::off) {
        require(!config.full && !config.q4 && config.source==HipMtpDraftHeadSource::q8_0 &&
            config.hidden_size%weight::Q4G64Storage::elements==0U,
            "MTP IU4 requires a Q8_0 vocabulary subset without a Q4_0 copy");
        p.iu4=q6p::iu4::find_q4_g64(head,config.vocab_size,config.hidden_size);
        require(bool(p.iu4),"MTP IU4 requires the loaded target Q4G64 LM-head copy");
        p.row_bytes=static_cast<std::uint32_t>(weight::Q4G64Storage::row_bytes(config.hidden_size));
    }
    if(config.full) {
        require(config.base_tokens.empty() && !config.context_capacity && !config.q4,"MTP full draft head takes no vocabulary subset or Q4 copy");
        require(config.source==HipMtpDraftHeadSource::q8_0,"MTP full draft head reads a Q8_0 head (gather a BF16 head: base_tokens = every id)");
        p.capacity=p.rows=config.vocab_size;
    } else {
        const auto capacity=static_cast<std::uint64_t>(config.base_tokens.size())+config.context_capacity;
        require(capacity && capacity<=config.vocab_size,"MTP draft vocabulary subset is empty or exceeds the vocabulary");
        p.capacity=static_cast<std::uint32_t>(capacity);
    }
    p.config=std::move(config);
    try {
        p.logits=p.device<float>(p.capacity);
        p.partials=p.device<Partial>((p.capacity-1U)/threads+1U);
        p.done=p.device<std::uint32_t>(1);
        hip_check(hipMemsetAsync(p.done,0,sizeof(std::uint32_t),p.stream),"MTP draft argmax ticket init");
        p.halt=p.device<std::uint32_t>(1);
        hip_check(hipMemsetAsync(p.halt,0,sizeof(std::uint32_t),p.stream),"MTP draft cut word init");
        p.hidden16=p.device<std::uint16_t>(p.config.hidden_size);
        p.schedule=p.device<spec::MtpDraftSchedule>(1U);
        p.slots=p.device<std::uint32_t>(max_slots);
        hip_check(hipMemsetAsync(p.slots,0,max_slots*sizeof(std::uint32_t),p.stream),"MTP draft slot init");
        hip_check(hipHostMalloc(reinterpret_cast<void**>(&p.reply),sizeof(Reply),hipHostMallocMapped|hipHostMallocCoherent),"MTP draft mapped reply");
        hip_check(hipHostGetDevicePointer(reinterpret_cast<void**>(&p.device_reply),p.reply,0),"MTP draft mapped reply view");
        *p.reply=Reply{};
        if(!p.config.full) {
            p.seen.assign(p.config.vocab_size,0U);
            p.compact=p.device<std::uint8_t>(static_cast<std::uint64_t>(p.capacity)*(p.config.q4?p.config.hidden_size/32U*18U:p.row_bytes));
            p.ids=p.device<std::uint32_t>(p.capacity);
            hip_check(hipHostMalloc(reinterpret_cast<void**>(&p.host_ids),p.capacity*sizeof(std::uint32_t),hipHostMallocDefault),"MTP draft pinned ids");
            p.base_rows=p.admit(p.config.base_tokens,static_cast<std::uint32_t>(p.config.base_tokens.size()));
            p.context_dropped=0;
            require(p.base_rows || p.config.context_capacity,"MTP draft base vocabulary has no valid id");
        }
        if(const char* v=::strix::levers::raw("STRIX_MTP_DRAFT_TOP2");v && v[0]!='0')
            hip_check(hipHostMalloc(reinterpret_cast<void**>(&p.runner_logits),static_cast<std::size_t>(max_slots)*p.capacity*sizeof(float),
                hipHostMallocDefault),"MTP draft runner-up logits");
        hip_check(hipStreamSynchronize(p.stream),"MTP draft head setup");
    } catch(...) {impl_.reset();throw;}
}
HipMtpDraftHead::~HipMtpDraftHead()=default;
void HipMtpDraftHead::observe(std::span<const std::uint32_t> tokens) {
    auto& p=*impl_;if(p.config.full) return;
    p.context_rows+=p.admit(tokens,p.config.context_capacity-p.context_rows);
}
bool HipMtpDraftHead::paired_selector() const noexcept { return impl_->config.selector != nullptr; }
void HipMtpDraftHead::begin_chain() {*impl_->reply=Reply{};impl_->cut=spec::MtpDraftCut{};}
void HipMtpDraftHead::arm_cut(const spec::MtpDraftCut& cut,void* stream,const spec::MtpDraftSchedule& schedule) {
    auto& p=*impl_;
    require(stream==p.stream && cut.requested<=p.config.max_depth && !__atomic_load_n(&p.reply->completed,__ATOMIC_ACQUIRE),
        "MTP draft cut must be armed on the head stream before the chain's first step");
    if(cut.flags & spec::MtpDraftCut::schedule) {
        hipLaunchKernelGGL(reset_scheduled_cut,dim3(1),dim3(1),0,p.stream,p.halt,p.schedule,schedule);
        hip_check(hipGetLastError(),"MTP draft schedule upload");
    } else hip_check(hipMemsetAsync(p.halt,0,sizeof(std::uint32_t),p.stream),"MTP draft cut word reset");
    p.cut=cut;
}
const std::uint32_t* HipMtpDraftHead::armed_halt() const {return impl_->armed_halt();}
std::uint32_t HipMtpDraftHead::cut() const {return __atomic_load_n(&impl_->reply->cut,__ATOMIC_ACQUIRE);}
std::uint32_t HipMtpDraftHead::completed_steps() const {
    return __atomic_load_n(&impl_->reply->completed,__ATOMIC_ACQUIRE);
}
void HipMtpDraftHead::launch(const std::uint16_t* hidden,std::uint32_t step,void* stream) {
    auto& p=*impl_;
    require(step<p.config.max_depth && stream==p.stream && p.rows,"MTP draft head step/stream is invalid");
    const bool fused=p.config.iu4==HipMtpDraftHeadIu4::fused;
    if (auto* pair = p.config.selector) {
        require(!p.runner_logits && !p.armed_halt(), "paired MTP selector needs greedy fixed proposals without logit copies");
        const auto rank = pair->rank();
        const auto slice = spec::MtpSelectorSplit::make(p.rows, rank);
        const auto v = pair->views(slice.bytes());
        const auto blocks = p.config.hidden_size / 32U;
        const auto* bank = p.compact + std::size_t{slice.first} * (p.config.q4 ? blocks * 18U : p.row_bytes);
        if (p.config.q4) {
            hipLaunchKernelGGL(draft_q4_head,dim3((slice.rows+7U)/8U),dim3(256),0,p.stream,
                hidden,bank,blocks,slice.rows,p.logits,static_cast<const std::uint32_t*>(nullptr));
            hip_check(hipGetLastError(), "MTP draft Q4 slice");
        } else {
            launch_hip_q8_head_rows(hidden, bank, p.config.hidden_size, slice.rows, p.logits, stream);
        }
        const auto select = [&]<bool Second>() {
            auto* local = static_cast<uint4*>(v.local);
            const auto* remote = static_cast<const uint4*>(v.remote);
            hipLaunchKernelGGL(draft_selector_partials<Second>, dim3((slice.rows-1U)/threads+1U),
                dim3(threads), 0, p.stream, p.logits, p.ids + slice.first, slice.rows, local);
            hip_check(hipGetLastError(), "MTP selector blocks");
            pair->exchange(hidden, p.config.hidden_size, p.rows, step, p.selector_ids, stream);
            hipLaunchKernelGGL(draft_selector_finish<Second>, dim3(1), dim3(threads), 0, p.stream,
                rank ? remote : local, rank ? local : remote, v.traps, slice.left_blocks,
                slice.blocks, step, p.slots, p.device_reply);
            hip_check(hipGetLastError(), "MTP selector finish");
        };
        if (p.config.runner_up) select.template operator()<true>();
        else select.template operator()<false>();
        return;
    }
    if(p.config.q4) {
        hipLaunchKernelGGL(draft_q4_head,dim3((p.rows+7U)/8U),dim3(256),0,p.stream,hidden,p.compact,p.config.hidden_size/32U,p.rows,p.logits,
            static_cast<const std::uint32_t*>(p.armed_halt()));
        hip_check(hipGetLastError(),"MTP draft Q4 head");
    } else if(p.iu4) {
        const mtp_draft_selector::Selection selection{p.ids,p.partials,p.done,step,p.slots,p.device_reply,
            p.armed_halt(),p.cut,p.armed_schedule(),p.config.runner_up};
        launch_hip_q4_g64_head_rows(hidden,p.compact,p.config.hidden_size,p.rows,p.logits,stream,selection,fused);
    }
    else launch_hip_q8_head_rows(hidden,p.config.full?static_cast<const void*>(p.head):p.compact,p.config.hidden_size,p.rows,p.logits,stream,
        p.armed_halt());
    if(p.runner_logits) {
        p.runner_rows[step]=p.rows;
        hip_check(hipMemcpyAsync(p.runner_logits+static_cast<std::uint64_t>(step)*p.capacity,p.logits,p.rows*sizeof(float),
            hipMemcpyDeviceToHost,p.stream),"MTP draft runner-up logits copy");
    }
    if(fused) return;
    const auto blocks=(p.rows-1U)/threads+1U;
    // One launch: every block writes its partial, the last block to take the ticket folds them.
    if(p.config.runner_up)
        hipLaunchKernelGGL(draft_argmax<true>,dim3(blocks),dim3(threads),0,p.stream,p.logits,p.ids,p.rows,p.partials,p.done,step,p.slots,p.device_reply,
            p.armed_halt(),p.cut,p.armed_schedule());
    else
        hipLaunchKernelGGL(draft_argmax<false>,dim3(blocks),dim3(threads),0,p.stream,p.logits,p.ids,p.rows,p.partials,p.done,step,p.slots,p.device_reply,
            p.armed_halt(),p.cut,p.armed_schedule());
    hip_check(hipGetLastError(),"MTP draft argmax");
}
void HipMtpDraftHead::launch(const float* hidden,std::uint32_t step,void* stream) {
    auto& p=*impl_;
    require(hidden && stream==p.stream,"MTP draft head FP32 hidden/stream is invalid");
    hipLaunchKernelGGL(draft_hidden_bf16,dim3((p.config.hidden_size+threads-1U)/threads),dim3(threads),0,p.stream,hidden,p.config.hidden_size,
        p.hidden16);
    hip_check(hipGetLastError(),"MTP draft hidden BF16");
    launch(p.hidden16,step,stream);
}
std::uint32_t HipMtpDraftHead::shared_rows(std::span<HipMtpDraftHead* const> heads) {
    require(hip_mtp_draft_head_batch_admitted(heads.size()),"MTP draft head batch size is invalid");
    for(auto* head:heads) require(head!=nullptr,"MTP draft head batch member is null");
    const auto& a=*heads.front()->impl_;
    std::uint32_t shared=a.rows;
    for(auto* head:heads) {
        const auto& b=*head->impl_;
        // Compact heads of one form (Q4 copies, or Q8_0 rows without a Q4 copy: a static prefix vocabulary).
        if(!hip_mtp_draft_head_batch_forms(a.config,b.config) || b.head!=a.head || b.runner_logits || !b.rows) return UINT32_MAX;
        std::uint32_t n=0;const auto limit=std::min(shared,b.rows);
        while(n<limit && a.host_ids[n]==b.host_ids[n]) ++n;
        shared=n;
    }
    return shared;
}
void HipMtpDraftHead::launch_rows(std::span<HipMtpDraftHead* const> heads,std::span<const std::uint16_t* const> hidden,
    std::uint32_t step,std::uint32_t shared,void* stream) {
    require(hip_mtp_draft_head_batch_admitted(heads.size()) && hidden.size()==heads.size() && stream,"MTP draft head batch is invalid");
    require(heads.front()!=nullptr,"MTP draft head batch member is null");
    const auto& a=*heads.front()->impl_;
    for(std::size_t t=0;t<heads.size();++t) {
        require(heads[t]!=nullptr,"MTP draft head batch member is null");
        const auto& p=*heads[t]->impl_;
        require(step<p.config.max_depth && p.rows && hip_mtp_draft_head_batch_forms(a.config,p.config) &&
            !p.runner_logits && p.head==a.head && shared<=p.rows && hidden[t],
            "MTP draft head batch member is incompatible");
    }
    const auto s=static_cast<hipStream_t>(stream);
    const auto total=static_cast<std::uint32_t>(heads.size());
    const auto blocks=a.config.hidden_size/32U;
    const auto strips=hip_mtp_draft_head_strip_count(total);
    // Tiled 8-row strip dispatch: n <= 8 runs one unchanged strip (bit-identical to incumbent),
    // and n = 9..64 tiles across <= 8-row strips while preserving DraftHeadRows kernarg size and per-lane bit identity.
    for(std::uint32_t strip_idx=0;strip_idx<strips;++strip_idx) {
        const auto strip=hip_mtp_draft_head_strip(total,strip_idx);
        const auto n=strip.count;
        DraftHeadRows h{};std::uint32_t tail_blocks=0,partial_blocks=0;
        for(std::uint32_t t=0;t<n;++t) {
            const auto member=strip.offset+t;
            auto& p=*heads[member]->impl_;
            h.hidden[t]=hidden[member];h.compact[t]=p.compact;h.logits[t]=p.logits;h.rows[t]=p.rows;h.ids[t]=p.ids;
            h.partials[t]=p.partials;h.done[t]=p.done;h.slots[t]=p.slots;h.reply[t]=p.device_reply;
            h.halt[t]=p.armed_halt();h.cut[t]=p.cut;h.schedule[t]=p.armed_schedule();
            tail_blocks=std::max(tail_blocks,(p.rows-shared+7U)/8U);partial_blocks=std::max(partial_blocks,(p.rows-1U)/threads+1U);
        }
        if(!a.config.q4) {
        // Q8_0 compact rows: rows [0, shared) are the same bytes in every member's copy (one gather rule from one
        // head), so the shared LM-head rows kernel reads them once for every member (each member's logits are the
        // one-token launch's bits); rows [shared, rows_t) run the one-token launcher on the member's own copy.
        // The shared rows kernel has no per-member stage gate, so a member whose device cut is armed keeps its own
        // gated one-token launch over all its rows: a member already halted on the GPU never gets its logits
        // rewritten (the Q4 form gates each member inside its shared kernel).
            bool together=false;
            std::array<bool,strip_batch> armed{},joined{};
            for(std::uint32_t t=0;t<n;++t) armed[t]=heads[strip.offset+t]->impl_->armed_halt()!=nullptr;
            const auto m=spec::draft_q8_shared_members(std::span<const bool>(armed.data(),n),joined);
            if(shared && m) {
                std::array<const std::uint16_t*,strip_batch> in{};std::array<float*,strip_batch> logits{};std::size_t j=0;
                for(std::uint32_t t=0;t<n;++t)
                    if(joined[t]) {in[j]=hidden[strip.offset+t];logits[j]=heads[strip.offset+t]->impl_->logits;++j;}
                together=launch_hip_q8_head_rows_shared(std::span<const std::uint16_t* const>(in.data(),m),
                    std::span<float* const>(logits.data(),m),a.compact,a.config.hidden_size,shared,stream);
            }
            for(std::uint32_t t=0;t<n;++t) {
                auto& p=*heads[strip.offset+t]->impl_;
                const auto first=spec::draft_q8_member_first_row(together,joined[t],shared);
                if(p.rows>first)
                    launch_hip_q8_head_rows(hidden[strip.offset+t],p.compact+static_cast<std::uint64_t>(first)*p.row_bytes,p.config.hidden_size,
                        p.rows-first,p.logits+first,stream,p.armed_halt());
            }
        } else if(shared) {
            const dim3 grid((shared+7U)/8U);
            switch(n) {
            case 1:hipLaunchKernelGGL(HIP_KERNEL_NAME(draft_q4_head_shared<1U>),grid,dim3(256),0,s,h,blocks,shared);break;
            case 2:hipLaunchKernelGGL(HIP_KERNEL_NAME(draft_q4_head_shared<2U>),grid,dim3(256),0,s,h,blocks,shared);break;
            case 3:hipLaunchKernelGGL(HIP_KERNEL_NAME(draft_q4_head_shared<3U>),grid,dim3(256),0,s,h,blocks,shared);break;
            case 4:hipLaunchKernelGGL(HIP_KERNEL_NAME(draft_q4_head_shared<4U>),grid,dim3(256),0,s,h,blocks,shared);break;
            case 5:hipLaunchKernelGGL(HIP_KERNEL_NAME(draft_q4_head_shared<5U>),grid,dim3(256),0,s,h,blocks,shared);break;
            case 6:hipLaunchKernelGGL(HIP_KERNEL_NAME(draft_q4_head_shared<6U>),grid,dim3(256),0,s,h,blocks,shared);break;
            case 7:hipLaunchKernelGGL(HIP_KERNEL_NAME(draft_q4_head_shared<7U>),grid,dim3(256),0,s,h,blocks,shared);break;
            default:hipLaunchKernelGGL(HIP_KERNEL_NAME(draft_q4_head_shared<8U>),grid,dim3(256),0,s,h,blocks,shared);break;
            }
            hip_check(hipGetLastError(),"MTP draft Q4 head batch (shared rows)");
        }
        if(a.config.q4 && tail_blocks) {
            hipLaunchKernelGGL(draft_q4_head_tails,dim3(tail_blocks,n),dim3(256),0,s,h,blocks,shared);
            hip_check(hipGetLastError(),"MTP draft Q4 head batch (own rows)");
        }
        if(a.config.runner_up)
            hipLaunchKernelGGL(draft_argmax_rows<true>,dim3(partial_blocks,n),dim3(threads),0,s,h,step);
        else
            hipLaunchKernelGGL(draft_argmax_rows<false>,dim3(partial_blocks,n),dim3(threads),0,s,h,step);
        hip_check(hipGetLastError(),"MTP draft argmax batch");
    }
}
const std::uint32_t* HipMtpDraftHead::device_token(std::uint32_t step) const {
    require(step<impl_->config.max_depth,"MTP draft token slot is invalid");return impl_->slots+step;
}
std::vector<std::uint32_t> HipMtpDraftHead::read(std::uint32_t count) const {
    const auto& p=*impl_;require(count<=p.config.max_depth,"MTP draft read exceeds depth");
    const auto status=__atomic_load_n(&p.reply->status,__ATOMIC_ACQUIRE);
    // A paired selector step whose packets disagree fails its status too; name it first (a protocol fault, not a NaN).
    const auto drift=__atomic_load_n(&p.reply->drift,__ATOMIC_ACQUIRE);
    require(!(drift&(count>=32U?~0U:(1U<<count)-1U)),"MTP draft selector packets differ between ranks (rows, depth, exchange or vocabulary)");
    require(!(status&((count>=16U?0U:(1U<<(2U*count)))-1U)),"MTP draft head selected a non-finite row");
    std::vector<std::uint32_t> tokens(p.reply->tokens,p.reply->tokens+count);
    for(const auto token:tokens) require(token<p.config.vocab_size,"MTP draft head produced out-of-vocabulary token");
    return tokens;
}
std::uint32_t HipMtpDraftHead::step_token(std::uint32_t step) const {
    const auto& p=*impl_;require(step<p.config.max_depth,"MTP draft token step is invalid");
    const volatile std::uint32_t* mapped=p.reply->tokens;return mapped[step];
}
float HipMtpDraftHead::probability(std::uint32_t step) const {
    const auto& p=*impl_;require(step<p.config.max_depth,"MTP draft probability step is invalid");
    const volatile float* mapped=p.reply->probabilities;return mapped[step];
}
void HipMtpDraftHead::wait_step(std::uint32_t step,void* raw_stream) const {wait_published(step,raw_stream,false);}
void HipMtpDraftHead::wait_step_or_cut(std::uint32_t step,void* raw_stream) const {wait_published(step,raw_stream,true);}
void HipMtpDraftHead::wait_published(std::uint32_t step,void* raw_stream,bool or_cut) const {
    const auto& p=*impl_;require(step<p.config.max_depth && raw_stream,"MTP draft wait step/stream is invalid");
    // The stream that carries the step: the head's own, or the multi-session draft batch stream.
    const auto stream=static_cast<hipStream_t>(raw_stream);
    // STRIX_MTP_DRAFT_POLL=0 synchronises the stream as before.
    static const bool poll=strix::envcfg::flag("STRIX_MTP_DRAFT_POLL", true);
    if(poll) {
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(50);
        for(unsigned spin=0;;++spin) {
            if(__atomic_load_n(&p.reply->completed,__ATOMIC_ACQUIRE)>step) return;
            // A cut is stored before its step's count; steps after it never publish one.
            if(or_cut && __atomic_load_n(&p.reply->cut,__ATOMIC_ACQUIRE)) return;
            if((spin&1023U)==1023U) {
                const auto state=hipStreamQuery(stream);
                if(state!=hipErrorNotReady) break; // idle or failed: the synchronisation returns or reports it
                if(std::chrono::steady_clock::now()>deadline) break;
            }
        }
    }
    hip_check(hipStreamSynchronize(stream),"MTP draft early-stop step");
}
void HipMtpDraftHead::read_logits(std::vector<float>& out) const {
    const auto& p=*impl_;
    require(!p.config.selector, "distributed MTP selector has no complete logit plane");
    out.resize(p.rows);
    hip_check(hipMemcpyAsync(out.data(),p.logits,p.rows*sizeof(float),hipMemcpyDeviceToHost,p.stream),"MTP draft logits readback");
    hip_check(hipStreamSynchronize(p.stream),"MTP draft logits readback completion");
}
std::span<const std::uint32_t> HipMtpDraftHead::host_ids() const noexcept {
    const auto& p=*impl_;return p.config.full?std::span<const std::uint32_t>{}:std::span<const std::uint32_t>(p.host_ids,p.rows);
}
void HipMtpDraftHead::set_token(std::uint32_t step,std::uint32_t token,void* stream) {
    auto& p=*impl_;require(step<p.config.max_depth && stream==p.stream && token<p.config.vocab_size,"MTP draft token override is invalid");
    hip_check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(p.slots+step),static_cast<int>(token),1,p.stream),"MTP draft token override");
    p.reply->tokens[step]=token;
}
std::uint32_t* HipMtpDraftHead::device_token_slot(std::uint32_t step) {
    require(step<impl_->config.max_depth,"MTP draft token slot is invalid");return impl_->slots+step;
}
std::uint32_t HipMtpDraftHead::capacity() const noexcept {return impl_->capacity;}
void HipMtpDraftHead::record_token(std::uint32_t step,std::uint32_t token) {
    auto& p=*impl_;require(step<p.config.max_depth && token<p.config.vocab_size,"MTP draft token record is invalid");
    p.reply->tokens[step]=token;
}
bool HipMtpDraftHead::records_runner_up() const noexcept {return impl_->runner_logits!=nullptr;}
bool HipMtpDraftHead::runner_up(std::uint32_t step,std::uint32_t& token,float& probability) const {
    const auto& p=*impl_;
    if(!p.runner_logits || step>=p.config.max_depth || p.runner_rows[step]<2U) return false;
    const auto* l=p.runner_logits+static_cast<std::uint64_t>(step)*p.capacity;const auto rows=p.runner_rows[step];
    auto id=[&](std::uint32_t r){return p.config.full?r:p.host_ids[r];};
    auto better=[&](std::uint32_t a,std::uint32_t b){return l[a]>l[b] || (l[a]==l[b] && id(a)<id(b));};
    std::uint32_t first=UINT32_MAX,second=UINT32_MAX;
    for(std::uint32_t r=0;r<rows;++r) {
        if(!std::isfinite(l[r])) continue;
        if(first==UINT32_MAX || better(r,first)) {second=first;first=r;}
        else if(second==UINT32_MAX || better(r,second)) second=r;
    }
    if(second==UINT32_MAX) return false;
    double sum=0.0;for(std::uint32_t r=0;r<rows;++r) if(std::isfinite(l[r])) sum+=std::exp(static_cast<double>(l[r])-l[first]);
    token=id(second);probability=static_cast<float>(std::exp(static_cast<double>(l[second])-l[first])/sum);return true;
}
float HipMtpDraftHead::runner_up_probability(std::uint32_t step) const {
    const auto& p=*impl_;require(step<p.config.max_depth,"MTP draft runner-up step is invalid");
    if(!p.config.runner_up) return 0.0F;
    const volatile float* mapped=p.reply->runner_up;return mapped[step];
}
bool HipMtpDraftHead::full() const noexcept {return impl_->config.full;}
HipMtpDraftHeadStats HipMtpDraftHead::stats() const noexcept {
    const auto& p=*impl_;return {p.rows,p.base_rows,p.context_rows,p.context_dropped};
}
const float* HipMtpDraftHead::logits() const noexcept {return paired_selector() ? nullptr : impl_->logits;}
const std::uint32_t* HipMtpDraftHead::ids() const noexcept {return impl_->ids;}
} // namespace strix
