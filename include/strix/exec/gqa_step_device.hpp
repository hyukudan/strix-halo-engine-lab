#pragma once
#include "strix/weight/formats/packed_four_device.hpp"

namespace strix::exec::dense_step {
__device__ inline float shuffle(float x, unsigned mask) {
#if defined(__HIPCC__)
    return __shfl_xor(x,mask,32);
#else
    return __shfl_xor_sync(0xffffffffU,x,mask);
#endif
}

__device__ inline float fractional_round(float x) {
    float lo=x, hi=x;
    for (unsigned d=16; d; d/=2) {
        lo=fminf(lo,shuffle(lo,d));
        hi=fmaxf(hi,shuffle(hi,d));
    }
    float s=__half2float(__float2half(fmaxf((hi>lo ? hi-lo : fabsf(hi))/15.F,0x1p-24F)));
    float o=__half2float(__float2half(lo/s));
    return (fminf(15.F,fmaxf(0.F,nearbyintf(x/s-o)))+o)*s;
}

// Gather a layer into the interleaved per-token context in one launch.
__global__ void store_tap(float* dst, const float* src, unsigned width, unsigned stride) {
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i<width) dst[blockIdx.y*stride+i]=src[blockIdx.y*width+i];
}

// Split-half rotation. One CTA per head, packed KV rows follow Q heads.
__global__ void store_heads(float* q, const float* k, const float* v, __half* cache,
                            const unsigned* start, unsigned capacity, unsigned heads,
                            unsigned kv, float theta, bool fractional) {
    unsigned h=blockIdx.x, r=blockIdx.y, t=threadIdx.x, pos=*start+r;
    bool query=h<heads;
    unsigned i=(query ? r*heads+h : r*kv+h-heads)*128+t;
    const float* src=query?q:k;
    float a=src[i], b=src[i+64];
    if (theta>0) {
        float angle=pos*powf(theta,-float(t)/64.F);
        float c=cosf(angle), s=sinf(angle);
        float tmp=a*c-b*s;
        b=b*c+a*s;
        a=tmp;
    }
    if (query) {
        __syncthreads();
        q[i]=a;
        q[i+64]=b;
    } else {
        unsigned j=((pos%capacity)*kv+h-heads)*256+t;
        float u=v[i], w=v[i+64];
        if (fractional) {
            a=fractional_round(a);
            b=fractional_round(b);
            u=fractional_round(u);
            w=fractional_round(w);
        }
        cache[j]=__float2half(a);
        cache[j+64]=__float2half(b);
        cache[j+128]=__float2half(u);
        cache[j+192]=__float2half(w);
    }
}

// Per-row slot and sequence coordinates for shared-weight multi-slot attention.
// end == 0: causal attention up to pos; end > 0: noncausal block attention up to end - 1.
struct RowPos {
    unsigned slot;
    unsigned pos;
    unsigned end;
};

__global__ void store_heads_batched(float* q, const float* k, const float* v, __half* cache,
                                    const RowPos* rows, std::size_t slot_stride, unsigned capacity,
                                    unsigned heads, unsigned kv, float theta, bool fractional) {
    unsigned h=blockIdx.x, r=blockIdx.y, t=threadIdx.x;
    const RowPos rp=rows[r];
    unsigned pos=rp.pos;
    bool query=h<heads;
    unsigned i=(query ? r*heads+h : r*kv+h-heads)*128+t;
    const float* src=query?q:k;
    float a=src[i], b=src[i+64];
    if (theta>0) {
        float angle=pos*powf(theta,-float(t)/64.F);
        float c=cosf(angle), s=sinf(angle);
        float tmp=a*c-b*s;
        b=b*c+a*s;
        a=tmp;
    }
    if (query) {
        __syncthreads();
        q[i]=a;
        q[i+64]=b;
    } else {
        std::size_t j=std::size_t{rp.slot}*slot_stride+std::size_t{((pos%capacity)*kv+h-heads)*256+t};
        float u=v[i], w=v[i+64];
        if (fractional) {
            a=fractional_round(a);
            b=fractional_round(b);
            u=fractional_round(u);
            w=fractional_round(w);
        }
        cache[j]=__float2half(a);
        cache[j+64]=__float2half(b);
        cache[j+128]=__float2half(u);
        cache[j+192]=__float2half(w);
    }
}

// One wave per query head, online softmax without a context-sized score buffer.
__device__ __forceinline__ void accumulate_kv(const float* a, const __half* entry,
                                               float* acc, float& peak, float& denom) {
    float dot=0;
#pragma unroll
    for (int d=0; d<4; ++d) dot+=a[d]*__half2float(entry[32*d]);
    for (unsigned d=16; d; d/=2) dot+=shuffle(dot,d);
    float score=dot*0.08838834764831844F;
    float next=fmaxf(peak,score);
    float old=expf(peak-next), add=expf(score-next);
    denom=denom*old+add;
#pragma unroll
    for (int d=0; d<4; ++d)
        acc[d]=acc[d]*old+add*__half2float(entry[128+32*d]);
    peak=next;
}

// Capacity includes the entire uncommitted block so advancing start by just
// the accepted prefix is sufficient to roll back, even across ring wrap.
// Keep each query's original online reduction order. A wave loads
// one K,V pair for all Queries, masking each sliding window separately.
template<unsigned Queries=1, unsigned Waves=1, bool Split=false>
__global__ void causal_gate(float* q, const float* gate, const __half* cache,
                            const unsigned* start, unsigned capacity, unsigned window,
                            unsigned heads, unsigned kv, unsigned noncausal=0,
                            float* partial=nullptr) {
    constexpr unsigned tile=Waves==1 ? 1 : 16;
    __shared__ __half staged[tile][256];
    const unsigned base=blockIdx.y*Queries*Waves;
    const unsigned row=base+threadIdx.x/32*Queries;
    unsigned h=blockIdx.x, t=threadIdx.x%32;
#if defined(__HIPCC__)
    const unsigned pos=*start+row;
#endif
    unsigned i=(row*heads+h)*128+t;
    unsigned begin=*start+base;
    unsigned first=window && begin>=window ? begin+1-window : 0;
    float a[Queries][4], acc[Queries][4]{}, peak[Queries], denom[Queries]{};
#pragma unroll
    for (unsigned r=0; r<Queries; ++r) {
        peak[r]=-1e30F;
#pragma unroll
        for (int d=0; d<4; ++d) a[r][d]=q[i+r*heads*128+32*d];
    }
    unsigned last=noncausal ? *start+noncausal-1 : begin+Waves*Queries-1;
    if constexpr (Split) {
        static_assert(Queries==1 && Waves==1);
        unsigned span=(last-first+gridDim.z)/gridDim.z;
        first+=blockIdx.z*span;
        if (first+span-1<last) last=first+span-1;
    }
    for (unsigned p=first; p<=last; ++p) {
        const unsigned slot=(p-first)%tile;
        const __half* pair;
        if constexpr (Waves>1) {
            // All waves traverse the union of their windows in lockstep.
            if (!slot) {
                __syncthreads();
                for (unsigned u=threadIdx.x; u<tile*256; u+=32*Waves) {
                    unsigned index=p+u/256;
                    if (index<=last)
                        staged[u/256][u%256]=cache[((index%capacity)*kv+h/(heads/kv))*256+u%256];
                }
                __syncthreads();
            }
            pair=staged[slot]+t;
        } else {
            pair=cache+((p%capacity)*kv+h/(heads/kv))*256+t;
        }
#if defined(__HIPCC__)
        // Widen once for every query before masking. Moving conversions
        // inside the recurrence changes contraction on the tiled HIP path.
        float key[4],value[4];
#pragma unroll
        for (int d=0; d<4; ++d) {
            key[d]=__half2float(pair[32*d]);
            value[d]=__half2float(pair[128+32*d]);
        }
#pragma unroll
        for (unsigned r=0; r<Queries; ++r) {
            if constexpr (Queries*Waves>1)
                if ((!noncausal && p>pos+r) || (window && p+window<=pos+r)) continue;
            float dot=0;
#pragma unroll
            for (int d=0; d<4; ++d) dot+=a[r][d]*key[d];
            for (unsigned d=16; d; d/=2) dot+=shuffle(dot,d);
            float score=dot*0.08838834764831844F;
            float next=fmaxf(peak[r],score);
            float old=expf(peak[r]-next), add=expf(score-next);
            denom[r]=denom[r]*old+add;
#pragma unroll
            for (int d=0; d<4; ++d)
                acc[r][d]=acc[r][d]*old+add*value[d];
            peak[r]=next;
        }
#else
        static_assert(Queries==1 && Waves==1);
        accumulate_kv(a[0],pair,acc[0],peak[0],denom[0]);
#endif
    }
#pragma unroll
    for (unsigned r=0; r<Queries; ++r) {
#pragma unroll
        for (int d=0; d<4; ++d) {
            unsigned col=i+r*heads*128+32*d;
            if constexpr (Split) {
                auto out=partial+((row*heads+h)*gridDim.z+blockIdx.z)*132;
                out[t+32*d]=acc[r][d];
                if (!t && !d) {
                    out[128]=peak[r];
                    out[129]=denom[r];
                }
                continue;
            }
            q[col]=weight::scalar_float::bf16_round(acc[r][d]/denom[r]/(gate ? 1.F+expf(-gate[col]) : 1.F));
        }
    }
}

template<bool Split=false>
__global__ void causal_gate_batched(float* q, const float* gate, const __half* cache,
                                    const RowPos* rows, std::size_t slot_stride,
                                    unsigned capacity, unsigned window,
                                    unsigned heads, unsigned kv,
                                    float* partial=nullptr) {
    const unsigned row=blockIdx.y;
    const unsigned h=blockIdx.x, t=threadIdx.x%32;
    const RowPos rp=rows[row];
    const unsigned pos=rp.pos;
    const __half* slot_cache=cache+std::size_t{rp.slot}*slot_stride;
    unsigned i=(row*heads+h)*128+t;
    unsigned first=window && pos>=window ? pos+1-window : 0;
    unsigned last=rp.end ? rp.end-1 : pos;
    float a[4], acc[4]{}, peak=-1e30F, denom=0;
#pragma unroll
    for (int d=0; d<4; ++d) a[d]=q[i+32*d];
    if constexpr (Split) {
        unsigned span=(last-first+gridDim.z)/gridDim.z;
        first+=blockIdx.z*span;
        if (first+span-1<last) last=first+span-1;
    }
    for (unsigned p=first; p<=last; ++p) {
        const __half* pair=slot_cache+std::size_t{((p%capacity)*kv+h/(heads/kv))*256+t};
#if defined(__HIPCC__)
        float key[4], value[4];
#pragma unroll
        for (int d=0; d<4; ++d) {
            key[d]=__half2float(pair[32*d]);
            value[d]=__half2float(pair[128+32*d]);
        }
        float dot=0;
#pragma unroll
        for (int d=0; d<4; ++d) dot+=a[d]*key[d];
        for (unsigned d=16; d; d/=2) dot+=shuffle(dot,d);
        float score=dot*0.08838834764831844F;
        float next=fmaxf(peak,score);
        float old=expf(peak-next), add=expf(score-next);
        denom=denom*old+add;
#pragma unroll
        for (int d=0; d<4; ++d)
            acc[d]=acc[d]*old+add*value[d];
        peak=next;
#else
        accumulate_kv(a,pair,acc,peak,denom);
#endif
    }
#pragma unroll
    for (int d=0; d<4; ++d) {
        unsigned col=i+32*d;
        if constexpr (Split) {
            auto out=partial+((row*heads+h)*gridDim.z+blockIdx.z)*132;
            out[t+32*d]=acc[d];
            if (!t && !d) {
                out[128]=peak;
                out[129]=denom;
            }
            continue;
        }
        q[col]=weight::scalar_float::bf16_round(acc[d]/denom/(gate ? 1.F+expf(-gate[col]) : 1.F));
    }
}
#if defined(__HIPCC__)
// One wave merges up to 32 contiguous partitions. Empty tails have
// zero mass. Broadcast the rescaled masses in fixed sequence order.
inline constexpr unsigned gate_parts=32;
inline constexpr unsigned gate_workspace=gate_parts*132;
__global__ void combine_gate(float* q, const float* gate, const float* partial) {
    unsigned lane=threadIdx.x, head=blockIdx.x;
    partial+=head*gate_workspace;
    float peak=partial[lane*132+128], top=peak;
    for (unsigned d=16; d; d/=2) top=fmaxf(top,shuffle(top,d));
    float scale=expf(peak-top);
    float mass=partial[lane*132+129]*scale;
    for (unsigned d=16; d; d/=2) mass+=shuffle(mass,d);
    float sum[4]{};
    for (unsigned p=0; p<gate_parts; ++p) {
        float factor=__shfl(scale,p,32);
#pragma unroll
        for (unsigned d=0; d<4; ++d)
            sum[d]+=partial[p*132+lane+32*d]*factor;
    }
#pragma unroll
    for (unsigned d=0; d<4; ++d) {
        unsigned col=head*128+lane+32*d;
        q[col]=weight::scalar_float::bf16_round(sum[d]/mass/(gate ? 1.F+expf(-gate[col]) : 1.F));
    }
}

inline void split_gate(float* q, const float* gate, const __half* cache, const unsigned* start,
                       unsigned capacity, unsigned window, unsigned heads, unsigned kv,
                       unsigned rows, float* partial, hipStream_t stream, unsigned noncausal=0) {
    causal_gate<1,1,true><<<dim3(heads,rows,gate_parts),32,0,stream>>>(
        q,gate,cache,start,capacity,window,heads,kv,noncausal,partial);
    combine_gate<<<heads*rows,32,0,stream>>>(q,gate,partial);
}

inline void split_gate_batched(float* q, const float* gate, const __half* cache,
                               const RowPos* rows, std::size_t slot_stride,
                               unsigned capacity, unsigned window, unsigned heads, unsigned kv,
                               unsigned total_rows, float* partial, hipStream_t stream) {
    causal_gate_batched<true><<<dim3(heads,total_rows,gate_parts),32,0,stream>>>(
        q,gate,cache,rows,slot_stride,capacity,window,heads,kv,partial);
    combine_gate<<<heads*total_rows,32,0,stream>>>(q,gate,partial);
}
#endif
} // namespace strix::exec::dense_step
