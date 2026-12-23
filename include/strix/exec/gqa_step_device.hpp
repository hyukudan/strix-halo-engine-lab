#pragma once
#include "strix/weight/formats/fractional_q4_pack.hpp"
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

__device__ __forceinline__ void pack_warp_fractional_kv(float x, std::uint8_t* warp_codes,
                                                        weight::FractionalKV& out) {
    float lo=x, hi=x;
    for (unsigned d=16; d; d/=2) {
        lo=fminf(lo,shuffle(lo,d));
        hi=fmaxf(hi,shuffle(hi,d));
    }
    const __half s_h=__float2half(fmaxf((hi>lo ? hi-lo : fabsf(hi))/15.F,0x1p-24F));
    const float s=__half2float(s_h);
    const __half o_h=__float2half(lo/s);
    const float o=__half2float(o_h);
    const unsigned lane=threadIdx.x&31U;
    warp_codes[lane]=weight::fractional_q4_clamp_code(nearbyintf(x/s-o));
    __syncthreads();
    if (lane==0U) {
        weight::pack_q4_codes(warp_codes,__half_as_ushort(s_h),__half_as_ushort(o_h),out);
    }
    __syncthreads();
}

__device__ __forceinline__ float dequant_q4_lane(const weight::FractionalKV& group, unsigned lane) {
    const float s=__half2float(__ushort_as_half(group.scale));
    const float o=__half2float(__ushort_as_half(group.offset));
    const std::uint8_t code=weight::unpack_q4_code(group,lane);
    return (static_cast<float>(code)+o)*s;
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

__global__ void store_heads(float* q, const float* k, const float* v, weight::FractionalKV* cache,
                            const unsigned* start, unsigned capacity, unsigned heads,
                            unsigned kv, float theta) {
    __shared__ std::uint8_t warp_codes[2][32];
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
        const unsigned warp=t>>5U;
        weight::FractionalKV* groups=cache+(std::size_t{pos%capacity}*kv+(h-heads))*8ULL;
        float u=v[i], w=v[i+64];
        pack_warp_fractional_kv(a,warp_codes[warp],groups[warp]);
        pack_warp_fractional_kv(b,warp_codes[warp],groups[2U+warp]);
        pack_warp_fractional_kv(u,warp_codes[warp],groups[4U+warp]);
        pack_warp_fractional_kv(w,warp_codes[warp],groups[6U+warp]);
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

__global__ void store_heads_batched(float* q, const float* k, const float* v, weight::FractionalKV* cache,
                                    const RowPos* rows, std::size_t slot_stride, unsigned capacity,
                                    unsigned heads, unsigned kv, float theta) {
    __shared__ std::uint8_t warp_codes[2][32];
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
        const unsigned warp=t>>5U;
        weight::FractionalKV* groups=cache+std::size_t{rp.slot}*slot_stride
            +(std::size_t{pos%capacity}*kv+(h-heads))*8ULL;
        float u=v[i], w=v[i+64];
        pack_warp_fractional_kv(a,warp_codes[warp],groups[warp]);
        pack_warp_fractional_kv(b,warp_codes[warp],groups[2U+warp]);
        pack_warp_fractional_kv(u,warp_codes[warp],groups[4U+warp]);
        pack_warp_fractional_kv(w,warp_codes[warp],groups[6U+warp]);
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

__device__ __forceinline__ void accumulate_kv(const float* a, const weight::FractionalKV* entry,
                                               float* acc, float& peak, float& denom) {
    const unsigned lane=threadIdx.x&31U;
    float dot=0;
#pragma unroll
    for (int d=0; d<4; ++d) dot+=a[d]*dequant_q4_lane(entry[d],lane);
    for (unsigned d=16; d; d/=2) dot+=shuffle(dot,d);
    float score=dot*0.08838834764831844F;
    float next=fmaxf(peak,score);
    float old=expf(peak-next), add=expf(score-next);
    denom=denom*old+add;
#pragma unroll
    for (int d=0; d<4; ++d)
        acc[d]=acc[d]*old+add*dequant_q4_lane(entry[4+d],lane);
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

template<unsigned Queries=1, unsigned Waves=1, bool Split=false>
__global__ void causal_gate(float* q, const float* gate, const weight::FractionalKV* cache,
                            const unsigned* start, unsigned capacity, unsigned window,
                            unsigned heads, unsigned kv, unsigned noncausal=0,
                            float* partial=nullptr) {
    constexpr unsigned tile=Waves==1 ? 1 : 16;
    __shared__ weight::FractionalKV staged[tile][8];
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
        const weight::FractionalKV* pair;
        if constexpr (Waves>1) {
            if (!slot) {
                __syncthreads();
                for (unsigned u=threadIdx.x; u<tile*8; u+=32*Waves) {
                    unsigned index=p+u/8;
                    if (index<=last)
                        staged[u/8][u%8]=cache[(std::size_t{index%capacity}*kv+h/(heads/kv))*8ULL+u%8];
                }
                __syncthreads();
            }
            pair=staged[slot];
        } else {
            pair=cache+(std::size_t{p%capacity}*kv+h/(heads/kv))*8ULL;
        }
#if defined(__HIPCC__)
        float key[4], value[4];
#pragma unroll
        for (int d=0; d<4; ++d) {
            key[d]=dequant_q4_lane(pair[d],t);
            value[d]=dequant_q4_lane(pair[4+d],t);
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

template<bool Split=false>
__global__ void causal_gate_batched(float* q, const float* gate, const weight::FractionalKV* cache,
                                    const RowPos* rows, std::size_t slot_stride,
                                    unsigned capacity, unsigned window,
                                    unsigned heads, unsigned kv,
                                    float* partial=nullptr) {
    const unsigned row=blockIdx.y;
    const unsigned h=blockIdx.x, t=threadIdx.x%32;
    const RowPos rp=rows[row];
    const unsigned pos=rp.pos;
    const weight::FractionalKV* slot_cache=cache+std::size_t{rp.slot}*slot_stride;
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
        const weight::FractionalKV* pair=slot_cache+(std::size_t{p%capacity}*kv+h/(heads/kv))*8ULL;
#if defined(__HIPCC__)
        float key[4], value[4];
#pragma unroll
        for (int d=0; d<4; ++d) {
            key[d]=dequant_q4_lane(pair[d],t);
            value[d]=dequant_q4_lane(pair[4+d],t);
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
// WMMA FP16 FlashAttention-2 prefill kernel for gfx1151 (head_dim = 128).
// 4 waves/CTA (128 threads), BQ = 64 queries/CTA (16 queries/wave), BK = 32 keys/tile.
// S = K * Q^T and O^T += V^T * P map lane l to a single query row (l % 16), so
// online softmax max/sum and P-fragment packing need only a single lane^16 shuffle.
__global__ void causal_gate_wmma(float* q, const float* gate, const __half* cache,
                                 const unsigned* start, unsigned capacity, unsigned window,
                                 unsigned heads, unsigned kv, unsigned rows, unsigned noncausal=0) {
#if defined(__gfx1151__)
    using Fragment = _Float16 __attribute__((ext_vector_type(16)));
    using Acc = float __attribute__((ext_vector_type(8)));
    __shared__ _Float16 k_lds[32][136];
    __shared__ _Float16 v_lds[128][36];

    const unsigned tid = threadIdx.x;
    const unsigned wave = tid / 32;
    const unsigned lane = tid % 32;
    const unsigned q_local = lane % 16;
    const unsigned half_id = lane / 16;

    const unsigned h = blockIdx.x;
    const unsigned kh = h / (heads / kv);
    const unsigned q_base = blockIdx.y * 64;
    const unsigned q_row_base = q_base + wave * 16;
    const unsigned q_idx = q_row_base + q_local;
    const unsigned start_pos = *start;
    const unsigned q_pos = start_pos + q_idx;

    Fragment q_frag[8];
    if (q_idx < rows) {
        const float* q_ptr = q + (std::size_t{q_idx} * heads + h) * 128;
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) {
#pragma unroll
            for (unsigned j = 0; j < 16; ++j)
                q_frag[d][j] = static_cast<_Float16>(q_ptr[d * 16 + j]);
        }
    } else {
#pragma unroll
        for (unsigned d = 0; d < 8; ++d)
            q_frag[d] = Fragment{};
    }

    Acc o_acc[8]{};
    float peak = -1e30F;
    float denom = 0.0F;

    const unsigned begin = start_pos + q_base;
    const unsigned first = (window && begin >= window) ? (begin + 1 - window) : 0U;
    const unsigned q_end = (q_base + 63 < rows) ? (q_base + 63) : (rows - 1);
    const unsigned last_all = noncausal ? (start_pos + noncausal - 1) : (start_pos + q_end);
    const unsigned wave_q_end = (q_row_base + 15 < rows) ? (q_row_base + 15) : (rows - 1);
    const unsigned wave_last = noncausal ? last_all : (start_pos + wave_q_end);
    const unsigned wave_first = (window && (start_pos + q_row_base) >= window)
                                    ? (start_pos + q_row_base + 1 - window) : 0U;

    for (unsigned tile_p = first; tile_p <= last_all; tile_p += 32) {
        // Cooperatively load 32 K and V vectors (32 * 128 = 4096 halves; 128 threads -> 32 halves/thread).
        for (unsigned idx = tid; idx < 32 * 16; idx += 128) {
            const unsigned k_row = idx / 16;
            const unsigned d_blk = (idx % 16) * 8;
            const unsigned p = tile_p + k_row;
            if (p <= last_all) {
                const __half* entry = cache + (std::size_t{p % capacity} * kv + kh) * 256;
                uint4 kv_k = *reinterpret_cast<const uint4*>(entry + d_blk);
                uint4 kv_v = *reinterpret_cast<const uint4*>(entry + 128 + d_blk);
                __builtin_memcpy(&k_lds[k_row][d_blk], &kv_k, 16);
                _Float16 vh[8];
                __builtin_memcpy(vh, &kv_v, 16);
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                    v_lds[d_blk + j][k_row] = vh[j];
            } else {
                uint4 zero{0, 0, 0, 0};
                __builtin_memcpy(&k_lds[k_row][d_blk], &zero, 16);
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                    v_lds[d_blk + j][k_row] = static_cast<_Float16>(0.0F);
            }
        }
        __syncthreads();

#pragma unroll
        for (unsigned kb = 0; kb < 32; kb += 16) {
            const unsigned p0 = tile_p + kb;
            if (p0 > wave_last) break;
            if (p0 + 15 < wave_first) continue;

            Acc s_acc{};
#pragma unroll
            for (unsigned d = 0; d < 8; ++d) {
                Fragment k_frag;
                __builtin_memcpy(&k_frag, &k_lds[kb + q_local][d * 16], sizeof(k_frag));
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(k_frag, q_frag[d], s_acc);
            }

            float m_tile = peak;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned p = p0 + 2 * i + half_id;
                const bool valid = (p <= last_all) && (noncausal || p <= q_pos) &&
                                   (!window || p + window > q_pos);
                const float sc = valid ? (s_acc[i] * 0.08838834764831844F) : -1e30F;
                s_acc[i] = sc;
                m_tile = fmaxf(m_tile, sc);
            }
            m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));

            const float old_scale = expf(peak - m_tile);
            denom *= old_scale;
#pragma unroll
            for (unsigned d = 0; d < 8; ++d) {
#pragma unroll
                for (unsigned i = 0; i < 8; ++i)
                    o_acc[d][i] *= old_scale;
            }
            peak = m_tile;

            _Float16 my_p[8];
            float l_sum = 0.0F;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const float pv = (s_acc[i] > -1e29F) ? expf(s_acc[i] - m_tile) : 0.0F;
                my_p[i] = static_cast<_Float16>(pv);
                l_sum += pv;
            }
            denom += l_sum + __shfl_xor(l_sum, 16, 32);

            unsigned my_u[4];
            __builtin_memcpy(my_u, my_p, sizeof(my_u));
            unsigned peer_u[4];
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                peer_u[i] = __shfl_xor(my_u[i], 16, 32);
            _Float16 peer_p[8];
            __builtin_memcpy(peer_p, peer_u, sizeof(peer_p));

            Fragment p_frag;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                p_frag[2 * i] = half_id ? peer_p[i] : my_p[i];
                p_frag[2 * i + 1] = half_id ? my_p[i] : peer_p[i];
            }

#pragma unroll
            for (unsigned d = 0; d < 8; ++d) {
                Fragment v_frag;
                __builtin_memcpy(&v_frag, &v_lds[d * 16 + q_local][kb], sizeof(v_frag));
                o_acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v_frag, p_frag, o_acc[d]);
            }
        }
        __syncthreads();
    }

    if (q_idx < rows) {
        const float inv_denom = 1.0F / denom;
        const std::size_t base_col = (std::size_t{q_idx} * heads + h) * 128;
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) {
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const std::size_t col = base_col + d * 16 + 2 * i + half_id;
                float val = o_acc[d][i] * inv_denom;
                if (gate) val /= (1.0F + expf(-gate[col]));
                q[col] = weight::scalar_float::bf16_round(val);
            }
        }
    }
#else
    (void)q; (void)gate; (void)cache; (void)start; (void)capacity;
    (void)window; (void)heads; (void)kv; (void)rows; (void)noncausal;
#endif
}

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

inline void split_gate(float* q, const float* gate, const weight::FractionalKV* cache, const unsigned* start,
                       unsigned capacity, unsigned window, unsigned heads, unsigned kv,
                       unsigned rows, float* partial, hipStream_t stream, unsigned noncausal=0) {
    causal_gate<1,1,true><<<dim3(heads,rows,gate_parts),32,0,stream>>>(
        q,gate,cache,start,capacity,window,heads,kv,noncausal,partial);
    combine_gate<<<heads*rows,32,0,stream>>>(q,gate,partial);
}

inline void split_gate_batched(float* q, const float* gate, const weight::FractionalKV* cache,
                               const RowPos* rows, std::size_t slot_stride,
                               unsigned capacity, unsigned window, unsigned heads, unsigned kv,
                               unsigned total_rows, float* partial, hipStream_t stream) {
    causal_gate_batched<true><<<dim3(heads,total_rows,gate_parts),32,0,stream>>>(
        q,gate,cache,rows,slot_stride,capacity,window,heads,kv,partial);
    combine_gate<<<heads*total_rows,32,0,stream>>>(q,gate,partial);
}
#endif
} // namespace strix::exec::dense_step
