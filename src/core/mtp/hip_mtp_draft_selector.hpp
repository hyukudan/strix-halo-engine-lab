#pragma once

#include "strix/hip_argmax_core.hpp"
#include "strix/spec/mtp/mtp_draft_cut.hpp"
#include "strix/spec/mtp/mtp_draft_head_memory.hpp"

#include <cmath>
#include <cstdint>

namespace strix::mtp_draft_selector {

inline constexpr unsigned threads=spec::mtp_draft_selector_threads;
inline constexpr std::uint32_t max_slots=spec::mtp_draft_selector_max_slots;

// second: the largest finite logit after the selected row (-inf when none; runner-up kernels only).
struct Partial {float value;std::uint32_t token,bad,valid;float sum,second;};
static_assert(sizeof(Partial)==spec::mtp_draft_selector_partial_bytes,"draft head admission charge prices Partial");
// cut: the armed device cut's chain depth plus one (0: no cut), stored before `completed`.
// drift: paired selector steps whose packets disagreed on rows, depth, exchange or vocabulary (bit per step), stored
// with the step's status before `completed`; such a step also fails its status (every partial is marked bad).
struct Reply {std::uint32_t tokens[max_slots];std::uint32_t status;float probabilities[max_slots];std::uint32_t completed;
    float runner_up[max_slots];std::uint32_t cut;std::uint32_t drift;};

struct Selection {
    const std::uint32_t* ids;
    Partial* partials;
    std::uint32_t* done;
    std::uint32_t step;
    std::uint32_t* slots;
    Reply* reply;
    std::uint32_t* halt;
    spec::MtpDraftCut cut;
    const spec::MtpDraftSchedule* schedule;
    bool runner_up;
};

__device__ __forceinline__ float block_sum(float* values,float value) {
    const auto lane=static_cast<unsigned>(threadIdx.x);
    values[lane]=value;__syncthreads();
    for(unsigned stride=threads/2;stride;stride>>=1U) {
        if(lane<stride) values[lane]+=values[lane+stride];
        __syncthreads();
    }
    return values[0];
}
// Shared first-max rule (strix::argmax, R2-07); sum/second ride along with the winner.
__device__ __forceinline__ Partial choose(Partial a,const Partial b) {return strix::argmax::choose(a,b);}
// choose() that also keeps the runner-up value: the other partial's best and both seconds compete.
// Partials cover disjoint rows, so a valid winner's token tells which side it came from.
__device__ __forceinline__ Partial choose_second(Partial a,const Partial b) {
    const auto best=choose(a,b);
    const float loser=a.valid && b.valid?(best.token==a.token?b.value:a.value):-INFINITY;
    const float second=fmaxf(fmaxf(a.second,b.second),loser);
    a=best;a.second=second;return a;
}
template<bool Second> __device__ __forceinline__ Partial combine(Partial a,const Partial b) {
    if constexpr(Second) return choose_second(a,b); else return choose(a,b);
}
template<bool Second, class Parts> __device__ __forceinline__ void draft_argmax_finish_body(Parts partials,std::uint32_t count,
    std::uint32_t step,std::uint32_t* slots,Reply* reply,std::uint32_t* halt,const spec::MtpDraftCut& cut,const spec::MtpDraftSchedule* schedule) {
    __shared__ Partial values[threads];
    const auto lane=static_cast<unsigned>(threadIdx.x);
    __shared__ float sums[threads];
    Partial value{0.0F,0,0,0,0.0F,-INFINITY};
    for(std::uint32_t i=lane;i<count;i+=threads) value=combine<Second>(value,partials[i]);
    const auto best=strix::argmax::block_reduce<threads>(values,lane,value,[](const Partial& a,const Partial& b){return combine<Second>(a,b);});
    float sum=0.0F;
    for(std::uint32_t i=lane;i<count;i+=threads) {
        const auto& p=partials[i];if(p.valid && best.valid) sum+=p.sum*expf(p.value-best.value);
    }
    sum=block_sum(sums,sum);
    if(!lane) {
        const auto failed=strix::argmax::status(best);
        // A failed row still feeds a valid id forward; the chain reader rejects it.
        const auto token=failed?0U:best.token;
        const float probability=failed?0.0F:1.0F/sum;
        slots[step]=token;reply->tokens[step]=token;reply->probabilities[step]=probability;
        if constexpr(Second) reply->runner_up[step]=failed?0.0F:expf(best.second-best.value)/sum;
        if(halt) {
            auto depth=cut.decide(step,probability);
            if(!depth && schedule && step+1U<cut.requested &&
               !schedule->keep(step+1U,reply->probabilities,reply->runner_up)) depth=step+2U;
            if(depth) {
                *halt=depth;
                __hip_atomic_store(&reply->cut,depth,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        if(failed) reply->status|=failed<<(2U*step);
        // Host pollers read the fields above once they observe this count (wait_step).
        __threadfence_system();
        __hip_atomic_store(&reply->completed,step+1U,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
    }
}
// One complete block, with the same reduction tree for local and distributed heads.
template<bool Second> __device__ __forceinline__ Partial selector_block(float logit,const std::uint32_t* ids,
    std::uint32_t rows) {
    __shared__ Partial values[threads];
    __shared__ float sums[threads];
    const auto lane=static_cast<unsigned>(threadIdx.x);
    const auto index=static_cast<std::uint64_t>(blockIdx.x)*threads+lane;
    Partial value{0.0F,0,0,0,0.0F,-INFINITY};
    if(index<rows) {
        const auto loaded=strix::argmax::load(logit,ids?ids[index]:static_cast<std::uint32_t>(index));
        value.value=loaded.value;value.token=loaded.token;value.bad=loaded.bad;value.valid=loaded.valid;
    }
    auto best=strix::argmax::block_reduce<threads>(values,lane,value,[](const Partial& a,const Partial& b){return combine<Second>(a,b);});
    best.sum=block_sum(sums,value.valid && best.valid?expf(value.value-best.value):0.0F);
    return best;
}
// One launch per depth for the argmax (R2-10). The last block to take
// a ticket folds the partials in order and rearms done for the next depth.
template<bool Second> __device__ __forceinline__ void reduce(float logit,const std::uint32_t* ids,
    std::uint32_t rows,Partial* partials,std::uint32_t* done,std::uint32_t step,std::uint32_t* slots,Reply* reply,
    std::uint32_t* halt,const spec::MtpDraftCut& cut,const spec::MtpDraftSchedule* schedule) {
    __shared__ bool last;
    const auto lane=static_cast<unsigned>(threadIdx.x);
    const std::uint32_t count=(rows-1U)/threads+1U;
    const auto best=selector_block<Second>(logit,ids,rows);
    if(!lane) {
        partials[blockIdx.x]=best;
        last=__hip_atomic_fetch_add(done,1U,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==count-1U;
    }
    __syncthreads();
    if(!last) return;
    // Acquire for every lane: the other blocks' partials are visible past this CU's caches.
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent");
    draft_argmax_finish_body<Second>(partials,count,step,slots,reply,halt,cut,schedule);
    if(!lane) __hip_atomic_store(done,0U,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
}

} // namespace strix::mtp_draft_selector
