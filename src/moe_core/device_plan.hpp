#pragma once
// Sync-free device MoE route planner shared by the prefill engines (GLM exact MoE, MiniMax prefill MoE), plus the
// item queue that lets grouped launches run from a device-built item table without a host round trip.
//
// Planner: three launches on the caller's stream, no host synchronization, no allocation.
//   rank    one thread per row: canonical ids, rank of the row among the block's earlier rows holding each expert
//   scan    one block: per-expert block prefixes, expert counts, then the policy's group/tile/item tables
//   scatter one thread per row: each (row, slot) pair at off[expert] + block prefix + rank, plus the shared pair
// Expert e's pairs come out in ascending row order, experts in ascending id, the shared expert (id kExperts, every row)
// last: the order of the engines' host plans, so the tables are byte-equal to them.
//
// Policy contract (engines keep only this glue):
//   static constexpr unsigned kExperts, kTopK;          routed experts, slots per row
//   static constexpr unsigned kRows;                    rows per rank/scatter block (multiple of 32)
//   static constexpr bool kDropInvalid;                 invalid row: true = no routed pairs, false = P::fallback ids
//   using Out = ...;                                    engine tables, carried by value in Args
//   __device__ static bool load(const Args<P>&, unsigned row, unsigned (&e)[kTopK], float (&w)[kTopK]);
//                                                       canonical slot order; returns true when the row is invalid
//   __device__ static void fallback(unsigned (&e)[kTopK], float (&w)[kTopK]);  (kDropInvalid == false)
//   __device__ static void finish(const Args<P>&, const unsigned* count, const unsigned* start);
//                                                       scan block, every thread; count/start [kExperts + 1] in LDS
//   __device__ static void routed(const Args<P>&, unsigned row, unsigned slot, unsigned e, float w, unsigned pos);
//   __device__ static void shared(const Args<P>&, unsigned row, unsigned pos);
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#include "device_plan_index.hpp"
#if defined(__HIPCC__)
#include "../core/ordered_reduce.hpp"
#include "../core/wave_uniform.hpp"
#endif

#include <cstddef>
#include <cstdint>

namespace strix::moe_core::device_plan {

namespace detail {

#if defined(__HIPCC__)
using Error = hipError_t;
using Stream = hipStream_t;
inline constexpr Error success = hipSuccess;
inline constexpr Error invalid = hipErrorInvalidValue;
inline Error launch_error() { return hipGetLastError(); }
inline Error clear(unsigned* p, std::size_t bytes, Stream stream) { return hipMemsetAsync(p, 0, bytes, stream); }
__device__ __forceinline__ unsigned ballot(bool active) { return static_cast<unsigned>(__ballot(active)); }
__device__ __forceinline__ unsigned shuffle(unsigned value, unsigned source) {
    // Default width (the wave size) as before the CUDA form existed: same machine code for existing HIP planners.
    return static_cast<unsigned>(__shfl(static_cast<int>(value), static_cast<int>(source)));
}
__device__ __forceinline__ unsigned wave_index(unsigned thread) { return ::strix::core::wave_index(thread); }
__device__ __forceinline__ unsigned wave_scan(unsigned value, unsigned lane) {
    return ::strix::core::ordered_reduce::wave_inclusive_scan(value, lane);
}
#else
using Error = cudaError_t;
using Stream = cudaStream_t;
inline constexpr Error success = cudaSuccess;
inline constexpr Error invalid = cudaErrorInvalidValue;
inline Error launch_error() { return cudaGetLastError(); }
inline Error clear(unsigned* p, std::size_t bytes, Stream stream) { return cudaMemsetAsync(p, 0, bytes, stream); }
__device__ __forceinline__ unsigned ballot(bool active) { return __ballot_sync(0xffffffffU, active); }
__device__ __forceinline__ unsigned shuffle(unsigned value, unsigned source) {
    return __shfl_sync(0xffffffffU, value, static_cast<int>(source), 32);
}
__device__ __forceinline__ unsigned wave_index(unsigned thread) { return thread / 32U; }
__device__ __forceinline__ unsigned wave_scan(unsigned value, unsigned lane) {
#pragma unroll
    for (unsigned distance = 1; distance < 32; distance *= 2U) {
        const unsigned previous = __shfl_up_sync(0xffffffffU, value, distance, 32);
        if (lane >= distance) value += previous;
    }
    return value;
}
#endif

} // namespace detail

// HIP spells the wave primitives exactly as before the CUDA form existed, so existing HIP planners compile to the same
// machine code; CUDA uses the detail helpers.
#if defined(__HIPCC__)
#define STRIX_DEVICE_PLAN_BALLOT(x) static_cast<unsigned>(__ballot(x))
#define STRIX_DEVICE_PLAN_SHUFFLE(v, s) static_cast<unsigned>(__shfl(static_cast<int>(v), static_cast<int>(s)))
#define STRIX_DEVICE_PLAN_WAVE_INDEX(t) ::strix::core::wave_index(t)
#define STRIX_DEVICE_PLAN_WAVE_SCAN(v, l) ::strix::core::ordered_reduce::wave_inclusive_scan(v, l)
#else
#define STRIX_DEVICE_PLAN_BALLOT(x) detail::ballot(x)
#define STRIX_DEVICE_PLAN_SHUFFLE(v, s) detail::shuffle(v, s)
#define STRIX_DEVICE_PLAN_WAVE_INDEX(t) detail::wave_index(t)
#define STRIX_DEVICE_PLAN_WAVE_SCAN(v, l) detail::wave_scan(v, l)
#endif

template <class P> struct Args {
    unsigned rows;
    const std::uint32_t* ids;  // device [rows][kTopK]
    const float* weights;      // device [rows][kTopK] (optional for policies that ignore weights)
    unsigned* blk;             // [blocks][kExperts] counts, then exclusive per-expert block prefixes
    unsigned* rank;            // [rows][kTopK] rank among the block's earlier rows holding the same expert
    unsigned* off;             // [kExperts + 1] expert offsets ([kExperts] = shared), policy may use further words
    unsigned* flag;            // set (|= 1) when any row is invalid
    typename P::Out out;
};

constexpr std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t{255}; }
// Scratch of the planner for up to `rows` rows: blk, rank, off (+ 2 policy words), each 256-byte aligned.
template <class P> constexpr std::size_t blocks_for(unsigned rows) { return (std::size_t{rows} + P::kRows - 1U) / P::kRows; }
template <class P> constexpr std::size_t scratch_bytes(unsigned rows) {
    return align256(blocks_for<P>(rows) * P::kExperts * sizeof(unsigned)) +
           align256(std::size_t{rows} * P::kTopK * sizeof(unsigned)) + align256((P::kExperts + 2U) * sizeof(unsigned));
}
// Carve the planner scratch out of `base` (sized by scratch_bytes(capacity)).
template <class P> inline void bind_scratch(Args<P>& a, void* base, unsigned capacity) {
    auto* b = static_cast<unsigned char*>(base);
    a.blk = reinterpret_cast<unsigned*>(b);
    a.rank = reinterpret_cast<unsigned*>(b + align256(blocks_for<P>(capacity) * P::kExperts * sizeof(unsigned)));
    a.off = a.rank + align256(std::size_t{capacity} * P::kTopK * sizeof(unsigned)) / sizeof(unsigned);
}

template <class P>
__device__ __forceinline__ bool load_row(const Args<P>& a, unsigned r, unsigned (&e)[P::kTopK], float (&w)[P::kTopK]) {
    bool bad = false;
    if (r < a.rows) {
        bad = P::load(a, r, e, w);
    } else {
#pragma unroll
        for (unsigned k = 0; k < P::kTopK; ++k) e[k] = P::kExperts, w[k] = 0.0F;
    }
    if (bad) {
        if constexpr (P::kDropInvalid) {
#pragma unroll
            for (unsigned k = 0; k < P::kTopK; ++k) e[k] = P::kExperts;
        } else {
            P::fallback(e, w);
        }
    }
    return bad;
}

template <class P> __global__ __launch_bounds__(P::kRows) void rank_kernel(Args<P> p) {
    constexpr unsigned E = P::kExperts, K = P::kTopK, W = P::kRows / 32U;
    __shared__ unsigned cnt[W][E];
    const unsigned tid = threadIdx.x, lane = tid & 31U, wave = tid >> 5U, r = blockIdx.x * P::kRows + tid;
    for (unsigned i = tid; i < W * E; i += P::kRows) (&cnt[0][0])[i] = 0;
    unsigned e[K];
    float w[K];
    if (load_row(p, r, e, w)) atomicOr(p.flag, 1U);
    __syncthreads();
    // Wave-local ranks: one pass per distinct expert held by any lane; lanes below hold earlier rows.
    unsigned rk[K] = {}, done = 0;
    constexpr unsigned all = (1U << K) - 1U;
#pragma unroll
    for (unsigned k = 0; k < K; ++k) if (e[k] >= E) done |= 1U << k;
    for (;;) {
        const unsigned pending = STRIX_DEVICE_PLAN_BALLOT(done != all);
        if (!pending) break;
        const unsigned leader = static_cast<unsigned>(__builtin_ctz(pending));
        unsigned mine = E;
#pragma unroll
        for (unsigned k = K; k-- > 0;) if (!(done >> k & 1U)) mine = e[k];
        const unsigned x = STRIX_DEVICE_PLAN_SHUFFLE(mine, leader);
        unsigned slot = K;
#pragma unroll
        for (unsigned k = 0; k < K; ++k) if (e[k] == x) slot = k;
        const unsigned holders = STRIX_DEVICE_PLAN_BALLOT(slot < K);
        if (slot < K) {
            rk[slot] = cnt[wave][x] + static_cast<unsigned>(__builtin_popcount(holders & ((1U << lane) - 1U)));
            done |= 1U << slot;
        }
        if (lane == leader) cnt[wave][x] += static_cast<unsigned>(__builtin_popcount(holders));
    }
    __syncthreads();
    // Waves cover consecutive rows: prefix the wave counts per expert, publish the block's counts.
    for (unsigned x = tid; x < E; x += P::kRows) {
        unsigned run = 0;
        for (unsigned v = 0; v < W; ++v) { const unsigned c = cnt[v][x]; cnt[v][x] = run; run += c; }
        p.blk[std::size_t{blockIdx.x} * E + x] = run;
    }
    __syncthreads();
    if (r < p.rows)
#pragma unroll
        for (unsigned k = 0; k < K; ++k) p.rank[std::size_t{r} * K + k] = e[k] < E ? rk[k] + cnt[wave][e[k]] : 0U;
}

template <class P> __global__ __launch_bounds__(1024) void scan_kernel(Args<P> p, unsigned blocks) {
    constexpr unsigned E = P::kExperts;
    __shared__ unsigned count[E + 1], start[E + 1];
    const unsigned tid = threadIdx.x;
    for (unsigned x = tid; x < E; x += blockDim.x) {
        count[x] = scan_column(p.blk,blocks,E,x);
    }
    if (tid == 0) count[E] = p.rows;
    __syncthreads();
    const unsigned lane = tid & 31U, wave = tid >> 5U;
    for (unsigned base = 0; base <= E; base += 1024U) {
        const unsigned x = base + tid, waves = (E - base) / 32U + 1U;
        const unsigned value = x <= E ? count[x] : 0U;
        const unsigned sum = STRIX_DEVICE_PLAN_WAVE_SCAN(value, lane);
        // Borrow this tile's first start entries for wave totals, then exclusive wave offsets.
        if (lane == 31U && wave < waves) start[base + wave] = sum;
        __syncthreads();
        if (wave == 0) {
            const unsigned total = lane < waves ? start[base + lane] : 0U;
            const unsigned prefix = STRIX_DEVICE_PLAN_WAVE_SCAN(total, lane);
            const unsigned carry = base ? start[base - 1U] + count[base - 1U] : 0U;
            if (lane < waves) start[base + lane] = carry + prefix - total;
        }
        __syncthreads();
        const unsigned offset = x <= E ? start[base + wave] + sum - value : 0U;
        __syncthreads(); // All waves must read their offsets before start is reused.
        if (x <= E) start[x] = p.off[x] = offset;
        __syncthreads();
    }
    P::finish(p, count, start);
}

template <class P> __global__ __launch_bounds__(P::kRows) void scatter_kernel(Args<P> p) {
    constexpr unsigned E = P::kExperts, K = P::kTopK;
    const unsigned r = blockIdx.x * P::kRows + threadIdx.x;
    if (r >= p.rows) return;
    unsigned e[K];
    float w[K];
    const bool bad = load_row(p, r, e, w);
    if (!(bad && P::kDropInvalid))
#pragma unroll
        for (unsigned k = 0; k < K; ++k)
            P::routed(p, r, k, e[k], w[k], scatter_position(p.off[e[k]],p.blk[std::size_t{blockIdx.x} * E + e[k]],p.rank[std::size_t{r} * K + k]));
    P::shared(p, r, p.off[E] + r);
}

// The three planner launches (rows > 0). Calls sharing scratch/tables must be ordered on `stream`.
template <class P> inline detail::Error enqueue(const Args<P>& a, detail::Stream stream) {
    const auto blocks = static_cast<unsigned>(blocks_for<P>(a.rows));
    rank_kernel<P><<<blocks, P::kRows, 0, stream>>>(a);
    detail::Error e = detail::launch_error();
    if (e != detail::success) return e;
    scan_kernel<P><<<1, 1024, 0, stream>>>(a, blocks);
    if ((e = detail::launch_error()) != detail::success) return e;
    scatter_kernel<P><<<blocks, P::kRows, 0, stream>>>(a);
    return detail::launch_error();
}

// Packed-assignment schedule of the same route planner. Unlike the row-rank schedule above, it accepts repeated
// experts within a row, runtime experts/top-k and whole-plan failure, and keeps ranks in packed 16-bit LDS counters
// during scatter (no per-assignment rank scratch). Each expert's output still ascends by row, then original slot.
// This schedule preserves the count/scan/scatter loop structure of its original implementation.
// Policy contract:
//   kExperts (even, power of two): table capacity; kTopK: scratch capacity bound, actual values passed to enqueue.
//   kThreads (multiple of 32), kAssignmentsPerWave: launch/partition policy, kCountLimit (65535): packed counter limit.
//   kHistogramBins: capped unique-row and batch-size histogram bins; kInvalid: whole-plan failure bit.
//   kSingleWriterScatter (optional, HIP): one lane reads and advances each wave-local packed prefix per step.
//   View; tables(View): offsets, touched, experts, begins, rows, slots pointers (only live words are written).
//   routes(View,row), expert(View,row,slot), status(View,row), invalid<Certificate>(View,row,slot,expert,experts,bool& unsafe).
//   kept(View,row,slot): only for enqueue(..., prune=true) (moe_core/route_prune.hpp): false = the assignment is not planned.
//   certificate(View): mark an unsafe wave; failure(View,tid,bits,count,rows) and summary(View,tid,status,
//   touched,batches,count,duplicates,maximum,rows,hist): engine summary adapters, including all reserved words.
//   publish(View), publish_assignment(View,assignment,row,slot,expert), publish_tiles(View): optional scatter epilogue.
// Histograms count unique rows per touched expert and assignments per batch, with the last bin saturated.
template<class P> struct PackedPlan {
    static constexpr unsigned kSpan=P::kThreads/32U*P::kAssignmentsPerWave;
    static constexpr unsigned kHead=2U+P::kExperts; // fail, status, repeat[experts], block counts
    static_assert(P::kExperts%2U==0U && (P::kExperts&(P::kExperts-1U))==0U);
    static_assert(P::kThreads%32U==0U && P::kThreads<=1024U && P::kExperts<=P::kThreads);
    static_assert(P::kHistogramBins>0U && 2U*P::kHistogramBins<=P::kThreads);
    static_assert(P::kAssignmentsPerWave%32U==0U && kSpan<=65535U);
    static_assert(P::kCountLimit==65535U); // two 16-bit counters in every LDS word
    static constexpr unsigned blocks_for(unsigned rows,unsigned top_k) { return (rows*top_k+kSpan-1U)/kSpan; }
    static constexpr std::size_t scratch_bytes(unsigned capacity) {
        return (std::size_t{kHead}+std::size_t{blocks_for(capacity,P::kTopK)}*P::kExperts)*sizeof(unsigned);
    }
    // Scratch is reserved once for capacity; enqueue never allocates. rows/top_k must fit that capacity.
    template<class Scatter = P>
    static detail::Error enqueue(typename P::View v,unsigned rows,unsigned experts,unsigned top_k,unsigned cap,
                                 unsigned* scratch,detail::Stream stream,bool certificate=false,bool prune=false);
};

template<class P,bool Certificate=false,bool Prune=false>
__global__ __launch_bounds__(P::kThreads) void csr_count_kernel(typename P::View v,unsigned rows,unsigned experts,unsigned top_k,unsigned* scratch) {
    const unsigned t=threadIdx.x,count=rows*top_k,k=blockIdx.x,first=k*PackedPlan<P>::kSpan,last=min(count,first+PackedPlan<P>::kSpan);
    __shared__ unsigned n_of[P::kExperts],failure,status;
    if(t<P::kExperts)n_of[t]=0U;
    if(t==0U){failure=0U;status=0U;}
    __syncthreads();
    bool unsafe=false;
    for(unsigned a=first+t;a<last;a+=P::kThreads) {
        const unsigned r=a/top_k,s=a%top_k,e=P::expert(v,r,s);
        if(P::template invalid<Certificate>(v,r,s,e,experts,unsafe))atomicOr(&failure,P::kInvalid);
        else {
            if constexpr(Prune)if(!P::kept(v,r,s))continue;
            atomicAdd(&n_of[e],1U);
            const unsigned* const route=P::routes(v,r);
            bool repeat=false;
            if constexpr(Prune){for(unsigned q=0;q<s;++q)repeat|=route[q]==e&&P::kept(v,r,q);}
            else
            for(unsigned q=0;q<s;++q)repeat|=route[q]==e;
            if(repeat)atomicAdd(scratch+2U+e,1U);
        }
    }
    if constexpr(Certificate) {
        const unsigned bad=STRIX_DEVICE_PLAN_BALLOT(unsafe);
        if(bad&&(t&31U)==0U)P::certificate(v);
    }
    const unsigned per=(rows+gridDim.x-1U)/gridDim.x;
    for(unsigned r=k*per+t;r<min(rows,(k+1U)*per);r+=P::kThreads){const unsigned s=P::status(v,r);if(s)atomicOr(&status,s);}
    __syncthreads();
    if(t==0U){if(failure)atomicOr(scratch,failure);if(status)atomicOr(scratch+1U,status);}
    if(t<P::kExperts)scratch[PackedPlan<P>::kHead+k*P::kExperts+t]=n_of[t];
}
template<class P,bool Prune=false>
__global__ __launch_bounds__(P::kThreads) void csr_scan_kernel(typename P::View v,unsigned rows,unsigned experts,unsigned top_k,unsigned cap,unsigned blocks,unsigned* scratch) {
    const auto& csr=P::tables(v);
    const unsigned t=threadIdx.x,count=rows*top_k;
    __shared__ unsigned n_of[P::kExperts],scan[3][P::kExperts],hist[2U*P::kHistogramBins],failure,status,duplicates,maximum;
    if(t==0){failure=scratch[0];status=scratch[1];duplicates=0U;maximum=0U;}
    if(t<2U*P::kHistogramBins)hist[t]=0U;
    __syncthreads();
    if(failure){P::failure(v,t,failure|status,count,rows);return;}
    if(t<P::kExperts) {
        // Exclusive prefix of the expert's count over the blocks, in block order (integer: any batching is the same
        // bits). kBatch loads in flight per round instead of one dependent L2 round trip per block.
        constexpr unsigned kBatch=16U;
        unsigned n=0U;
        unsigned* const c=scratch+PackedPlan<P>::kHead+t;
        for(unsigned k0=0;k0<blocks;k0+=kBatch) {
            unsigned x[kBatch];
#pragma unroll
            for(unsigned j=0;j<kBatch;++j)x[j]=k0+j<blocks?c[(k0+j)*P::kExperts]:0U;
#pragma unroll
            for(unsigned j=0;j<kBatch;++j)if(k0+j<blocks){c[(k0+j)*P::kExperts]=n;n+=x[j];}
        }
        if(n>P::kCountLimit)atomicOr(&failure,P::kInvalid);
        n_of[t]=n;
    }
    __syncthreads();
    if(failure){if(t==0U)atomicOr(scratch,failure);P::failure(v,t,failure|status,count,rows);return;}
    const unsigned n=t<P::kExperts?n_of[t]:0U,nb=(n+cap-1U)/cap;
    // Inclusive scans of (count, touched, batches) over the experts: one wave scan each, then the prefix of the wave
    // totals (2 barriers instead of 2 x log2(kExperts) + 1). Integer sums mod 2^32: the same bits as Hillis-Steele.
    {
        constexpr unsigned kScanWaves=P::kExperts/32U;
        static_assert(P::kExperts%32U==0U&&P::kExperts<=P::kThreads&&kScanWaves<=32U,"csr_scan: experts in whole waves");
        __shared__ unsigned wave_total[3][kScanWaves];
        const unsigned lane=t&31U,wave=STRIX_DEVICE_PLAN_WAVE_INDEX(t);
        unsigned in[3]={n,n!=0U,nb};
        if(t<P::kExperts) {
#pragma unroll
            for(unsigned k=0;k<3U;++k)in[k]=STRIX_DEVICE_PLAN_WAVE_SCAN(in[k],lane);
            if(lane==31U)for(unsigned k=0;k<3U;++k)wave_total[k][wave]=in[k];
        }
        __syncthreads();
        if(t<P::kExperts) {
#pragma unroll
            for(unsigned k=0;k<3U;++k){unsigned p=in[k];for(unsigned w=0;w<wave;++w)p+=wave_total[k][w];scan[k][t]=p;}
        }
        __syncthreads();
    }
    if(t<experts) {
        const unsigned off=scan[0][t]-n,touched=scan[1][t]-(n!=0U),batch=scan[2][t]-nb;
        csr.offsets[t]=off;
        if(t==experts-1U)csr.offsets[experts]=off+n;
        if(n) {
            csr.touched[touched]=t;atomicMax(&maximum,n);
            for(unsigned b=0;b<nb;++b){csr.experts[batch+b]=t;csr.begins[batch+b]=off+b*cap;atomicAdd(&hist[P::kHistogramBins+min(P::kHistogramBins,min(cap,n-b*cap))-1U],1U);}
            const unsigned unique=n-scratch[2U+t];
            atomicAdd(&hist[min(P::kHistogramBins,unique)-1U],1U);atomicAdd(&duplicates,n-unique);
        }
    }
    __syncthreads();
    // Prune: the plan holds the kept assignments only (the prefix scans above count kept ones).
    const unsigned planned=Prune?scan[0][P::kExperts-1U]:count;
    if(t==0U)csr.begins[scan[2][P::kExperts-1U]]=planned;
    P::summary(v,t,status,scan[1][P::kExperts-1U],scan[2][P::kExperts-1U],planned,duplicates,maximum,rows,hist);
}
#if defined(__HIPCC__)
// The two experts of a packed prefix share one writer. Publish the old word
// through a shuffle and rank lanes in input order. No assignment observes
// another lane's update to that word within this step.
__device__ __forceinline__ unsigned scatter_wave_prefix(
    unsigned* position, unsigned expert, unsigned lane, unsigned active) {
    const unsigned lane_bit = 1U << lane;
    const unsigned upper_lanes = STRIX_DEVICE_PLAN_BALLOT((expert & 1U) != 0U);
    unsigned rank = 0U;
    while (active != 0U) {
        const int leader = __builtin_ctz(active);
        const auto word = static_cast<unsigned>(__shfl(static_cast<int>(expert / 2U), leader, 32));
        const unsigned peers = STRIX_DEVICE_PLAN_BALLOT(expert / 2U == word) & active;
        const unsigned high = upper_lanes & peers;
        const unsigned low = peers ^ high;
        unsigned prefix = 0U;
        if (lane == static_cast<unsigned>(leader)) {
            prefix = position[word];
            position[word] = prefix + static_cast<unsigned>(__popc(low)) +
                (static_cast<unsigned>(__popc(high)) << 16U);
        }
        prefix = static_cast<unsigned>(__shfl(static_cast<int>(prefix), leader, 32));
        if ((peers & lane_bit) != 0U) {
            const bool upper = (expert & 1U) != 0U;
            rank = ((prefix >> (upper ? 16U : 0U)) & 0xffffU) +
                static_cast<unsigned>(__popc((upper ? high : low) & (lane_bit - 1U)));
        }
        active &= ~peers;
    }
    return rank;
}
#endif

template<class P,bool Prune=false>
__global__ __launch_bounds__(P::kThreads) void csr_scatter_kernel(typename P::View v,unsigned rows,unsigned top_k,const unsigned* scratch) {
    constexpr unsigned Waves=P::kThreads/32U;
    const auto& csr=P::tables(v);
    if(*reinterpret_cast<const volatile unsigned*>(scratch))return; // a failed CSR writes no rows / slots (as the base)
    [[maybe_unused]] const bool publish = [&] {
        if constexpr (requires { P::publish(v); }) return P::publish(v);
        return false;
    }();
    const unsigned t=threadIdx.x,lane=t&31U,wave=t/32U,count=rows*top_k,k=blockIdx.x;
    const unsigned first=min(count,k*PackedPlan<P>::kSpan+wave*P::kAssignmentsPerWave),last=min(count,first+P::kAssignmentsPerWave);
    __shared__ unsigned position[Waves][P::kExperts/2U];
    for(unsigned x=t;x<Waves*(P::kExperts/2U);x+=P::kThreads)position[x/(P::kExperts/2U)][x%(P::kExperts/2U)]=0U;
    __syncthreads();
    const auto expert_at=[&](unsigned a){return P::expert(v,a/top_k,a%top_k);};
    const auto planned=[&](unsigned a){if constexpr(Prune)return P::kept(v,a/top_k,a%top_k);else{(void)a;return true;}};
    // This counts a bounded partition. Packed integer addition is order independent,
    // and neither 16-bit field can carry into its neighbor.
    for(unsigned a=first+lane;a<last;a+=32U)if(planned(a))atomicAdd(&position[wave][expert_at(a)/2U],1U<<(16U*(expert_at(a)&1U)));
    __syncthreads();
    if(t<(P::kExperts/2U)) {
        unsigned lo=0U,hi=0U;
        for(unsigned w=0;w<Waves;++w){const unsigned c=position[w][t];position[w][t]=lo|hi<<16U;lo+=c&P::kCountLimit;hi+=c>>16U;}
    }
    __syncthreads();
    const unsigned* const base=scratch+PackedPlan<P>::kHead+k*P::kExperts;
    for(unsigned step=first;step<last;step+=32U) {
        const unsigned a=step+lane;
        const bool valid=a<last&&planned(a);
        const unsigned e=valid?expert_at(a):0U;
        unsigned active=STRIX_DEVICE_PLAN_BALLOT(valid),peers=0U;
#if defined(__HIPCC__)
        if constexpr (requires { requires P::kSingleWriterScatter; }) {
            const unsigned rank = scatter_wave_prefix(position[wave], e, lane, active);
            if (valid) {
                const unsigned at_pos = csr.offsets[e] + base[e] + rank;
                csr.rows[at_pos] = a / top_k;
                csr.slots[at_pos] = a % top_k;
            }
            // A later step may elect a different lane for the same word.
            if (step + 32U < last) {
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
                __builtin_amdgcn_wave_barrier();
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
            }
            continue;
        }
        while(active) {
            const int leader = static_cast<int>(__ffs(active)) - 1;
            const unsigned leader_e = static_cast<unsigned>(__shfl(static_cast<int>(e), leader, 32));
            const unsigned same=STRIX_DEVICE_PLAN_BALLOT(valid&&e==leader_e)&active;
            if(valid&&e==leader_e)peers=same;
            active&=~same;
        }
#else
        peers=__match_any_sync(0xffffffffU,e)&active;
        // SIMT warps may diverge. Read the previous prefix before any leader updates it.
        const unsigned slot=valid?csr.offsets[e]+base[e]+((position[wave][e/2U]>>(16U*(e&1U)))&P::kCountLimit):0U;
        __syncwarp();
#endif
        if(valid) {
#if defined(__HIPCC__)
            const unsigned slot=csr.offsets[e]+base[e]+((position[wave][e/2U]>>(16U*(e&1U)))&P::kCountLimit);
#endif
            const unsigned at_pos=slot+static_cast<unsigned>(__popc(peers&((1U<<lane)-1U)));
            csr.rows[at_pos]=a/top_k;csr.slots[at_pos]=a%top_k;
            if constexpr (requires { P::publish(v); })
                if (publish) P::publish_assignment(v, at_pos, a / top_k, a % top_k, e);
            if((peers&((1U<<lane)-1U))==0U)atomicAdd(&position[wave][e/2U],static_cast<unsigned>(__popc(peers))<<(16U*(e&1U)));
        }
#if !defined(__HIPCC__)
        __syncwarp();
#endif
    }
    if constexpr (requires { P::publish(v); })
        if (publish) P::publish_tiles(v);
}

template<class P>
template<class Scatter>
inline detail::Error PackedPlan<P>::enqueue(typename P::View v,unsigned rows,unsigned experts,unsigned top_k,unsigned cap,
                                           unsigned* scratch,detail::Stream stream,bool certificate,bool prune) {
    static_assert(PackedPlan<Scatter>::kSpan == kSpan && PackedPlan<Scatter>::kHead == kHead &&
                  Scatter::kThreads == P::kThreads);
    constexpr bool check_launch = [] {
        if constexpr (requires { P::kCheckLaunch; }) return P::kCheckLaunch;
        else return false;
    }();
    const unsigned blocks=blocks_for(rows,top_k);
    detail::Error e=detail::clear(scratch,kHead*sizeof(unsigned),stream);
    if(e!=detail::success)return e;
    if(prune) {
        if constexpr(requires { P::kept(v,0U,0U); }) {
            // Pruned plan (P::kept): the same three launches over the kept assignments; the default instantiations are untouched.
            if(certificate)csr_count_kernel<P,true,true><<<blocks,P::kThreads,0,stream>>>(v,rows,experts,top_k,scratch);
            else csr_count_kernel<P,false,true><<<blocks,P::kThreads,0,stream>>>(v,rows,experts,top_k,scratch);
            if constexpr (check_launch) if ((e = detail::launch_error()) != detail::success) return e;
            csr_scan_kernel<P,true><<<1,P::kThreads,0,stream>>>(v,rows,experts,top_k,cap,blocks,scratch);
            if constexpr (check_launch) if ((e = detail::launch_error()) != detail::success) return e;
            csr_scatter_kernel<Scatter,true><<<blocks,P::kThreads,0,stream>>>(v,rows,top_k,scratch);
            return detail::launch_error();
        } else {
            return detail::invalid;  // Optional policy hook: ordinary plans need not provide it.
        }
    }
    if(certificate)csr_count_kernel<P,true><<<blocks,P::kThreads,0,stream>>>(v,rows,experts,top_k,scratch);
    else csr_count_kernel<P><<<blocks,P::kThreads,0,stream>>>(v,rows,experts,top_k,scratch);
    if constexpr (check_launch) if ((e = detail::launch_error()) != detail::success) return e;
    csr_scan_kernel<P><<<1,P::kThreads,0,stream>>>(v,rows,experts,top_k,cap,blocks,scratch);
    if constexpr (check_launch) if ((e = detail::launch_error()) != detail::success) return e;
    csr_scatter_kernel<Scatter><<<blocks,P::kThreads,0,stream>>>(v,rows,top_k,scratch);
    return detail::launch_error();
}

// ---------------------------------------------------------------- device item queue
// A grouped launch whose item table (cta_begin prefixes ascending, `*count` items, `*total` CTAs) was built on the
// device. The grid is a host bound of `*total` (the planner flags a total above it); virtual CTA = blockIdx.x and the
// surplus CTAs return at once. Each CTA runs exactly the work of the host-planned launch's CTA of the same index, so
// outputs are bitwise those of the host table, and the body keeps the host kernel's registers (no loop: a persistent
// queue raised the tail kernels' VGPRs by 25..45 and cost occupancy).
template <class ItemT> struct ItemQueue {
    const ItemT* items;
    const unsigned* count;
    const unsigned* total;
};

template <class ItemT>
__device__ __forceinline__ const ItemT& find_item(const ItemT* items, unsigned count, unsigned vb) {
    unsigned lo = 0, hi = count;  // last item with cta_begin <= vb
    while (hi - lo > 1) {
        const unsigned mid = (lo + hi) / 2;
        if (items[mid].cta_begin <= vb) lo = mid;
        else hi = mid;
    }
    return items[lo];
}

// body(item, bx, by, bz) with the host kernels' decomposition of the CTA index inside the item.
template <class ItemT, class Body> __device__ __forceinline__ void run_items(const ItemQueue<ItemT>& q, Body&& body) {
    if (blockIdx.x >= *q.total) return;
    const ItemT it = find_item(q.items, *q.count, blockIdx.x);
    const unsigned local = blockIdx.x - it.cta_begin;
    body(it, local % it.gx, (local / it.gx) % it.gy, local / (it.gx * it.gy));
}

}  // namespace strix::moe_core::device_plan
