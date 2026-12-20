#pragma once
#include "strix/exec/gqa_step_device.hpp"
#include "../../attention_tile.cuh"

namespace strix::cuda::core::sm120 {
// Eight warps keep two queries each in registers. Stage the union of
// their causal intervals, including both ends of a wrapped ring.
__global__ void causal_rows(float* q, const float* gate, const __half* cache,
                            const unsigned* start, unsigned capacity, unsigned window,
                            unsigned heads, unsigned kv, unsigned rows) {
    __shared__ __align__(16) __half tile[32][256];
    unsigned h=blockIdx.x, t=threadIdx.x%32, base=blockIdx.y*16;
    unsigned r=base+threadIdx.x/32, pos=*start+r;
    unsigned begin=*start+base, end=*start+min(base+16,rows);
    if (window) begin=begin>=window ? begin+1-window : 0;
    else begin=0;
    float a[2][4]{}, acc[2][4]{}, peak[2]{-1e30F,-1e30F}, denom[2]{};
#pragma unroll
    for (unsigned u=0;u<2;++u) {
        unsigned i=((r+8*u)*heads+h)*128+t;
#pragma unroll
        for (int d=0;d<4;++d) if (r+8*u<rows) a[u][d]=q[i+32*d];
    }
    for (unsigned p=begin;p<end;p+=32) {
#pragma unroll
        for (unsigned k=threadIdx.x/32;k<32;k+=8) {
            if (p+k<end) {
                unsigned j=(((p+k)%capacity)*kv+h/(heads/kv))*256;
                reinterpret_cast<uint4*>(tile[k])[t]=reinterpret_cast<const uint4*>(cache+j)[t];
            }
        }
        __syncthreads();
        for (unsigned j=0;j<32 && p+j<end;++j) {
#pragma unroll
            for (unsigned u=0;u<2;++u) {
                unsigned last=pos+8*u;
                if (r+8*u<rows && p+j<=last && (!window || last-(p+j)<window))
                    exec::dense_step::accumulate_kv(a[u],tile[j]+t,acc[u],peak[u],denom[u]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned u=0;u<2;++u) if (r+8*u<rows) {
#pragma unroll
        for (int d=0;d<4;++d) {
            unsigned col=((r+8*u)*heads+h)*128+t+32*d;
            q[col]=weight::scalar_float::bf16_round(acc[u][d]/denom[u]/(1.F+expf(-gate[col])));
        }
    }
}
// Four warps share a 64-key panel. A quad owns two query rows with
// independent masks, including when a tile straddles the local ring seam.
// BF16 QK and PV change rounding, so only the experimental route calls this.
__global__ void tensor_attention(float* q, const float* gate, const __half* cache,
                                 const unsigned* start, unsigned capacity, unsigned window,
                                 unsigned heads, unsigned kv, unsigned rows) {
    constexpr int stride=136;
    __shared__ __align__(16) unsigned short k[64][stride], v[64][stride];
    unsigned lane=threadIdx.x%32, t=lane%4, h=blockIdx.x;
    unsigned base=blockIdx.y*64, row=base+threadIdx.x/32*16+lane/4;
    unsigned begin=*start+base, end=*start+min(base+64,rows);
    begin=window && begin>=window ? begin+1-window : 0;
    unsigned qa[8][4];
#pragma unroll
    for (unsigned j=0;j<8;++j) {
#pragma unroll
        for (unsigned i=0;i<4;++i) {
            unsigned r=row+8*(i%2), d=16*j+8*(i/2)+2*t;
            auto x=q+((r<rows?r:0)*heads+h)*128+d;
            qa[j][i]=attn::pack_bf16(x[0],x[1]);
        }
    }
    float o[16][4]{}, peak[2]{-1e30F,-1e30F}, den[2]{};
    // Increment the physical ring slot once per panel. For capacities
    // of at least one tile, each wrap takes at most one subtraction.
    unsigned slot=begin%capacity;
    unsigned kv_head=h/(heads/kv);
    for (unsigned p=begin;p<end;p+=64) {
#pragma unroll 2
        for (unsigned j=threadIdx.x;j<64*32;j+=128) {
            unsigned key=p+j/32, d=j%32*8;
            uint4 data{};
            if (key<end) {
                unsigned r=slot+j/32;
                if (r>=capacity) r-=capacity;
                if (capacity<64) r=key%capacity;
                unsigned i=(r*kv+kv_head)*256+d;
                data=*reinterpret_cast<const uint4*>(cache+i);
            }
            unsigned words[]={data.x,data.y,data.z,data.w};
#pragma unroll
            for (unsigned u=0;u<4;++u) {
                float2 pair=__half22float2(__halves2half2(__ushort_as_half(words[u]&65535U),
                                                          __ushort_as_half(words[u]>>16)));
                words[u]=attn::pack_bf16(pair.x,pair.y);
            }
            auto dst=d<128?k[j/32]:v[j/32];
            *reinterpret_cast<uint4*>(dst+d%128)=make_uint4(words[0],words[1],words[2],words[3]);
        }
        slot+=64;
        if (slot>=capacity) slot-=capacity;
        __syncthreads();
#pragma unroll 1
        for (unsigned j=0;j<64 && p+j<end;j+=16) {
            unsigned mask=0;
#pragma unroll
            for (unsigned u=0;u<2;++u) {
                unsigned r=row+8*u, last=*start+r;
                unsigned first=window && last>=window ? last+1-window : 0;
                unsigned lo=first>p+j ? min(16U,first-(p+j)) : 0;
                unsigned hi=r<rows && last>=p+j ? min(16U,last+1-(p+j)) : 0;
                if (hi>lo) mask|=((1U<<hi)-(1U<<lo))<<(16*u);
            }
            float scores[2][4];
            unsigned pa[4];
            attn::qk_tile16_qreg<128,stride>(scores,qa,k[j],lane);
            attn::online_softmax16_mask<16,true>(scores,mask,0.08838834764831844F*1.44269504089F,
                                                  peak,den,o,pa,lane);
            attn::pv_tile16<128,stride,true>(o,pa,v[j],lane,mask);
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned u=0;u<2;++u) {
        float sum=den[u];
        sum+=__shfl_xor_sync(0xffffffffU,sum,1);
        sum+=__shfl_xor_sync(0xffffffffU,sum,2);
        unsigned r=row+8*u;
        if (r<rows) {
#pragma unroll
            for (unsigned d=0;d<32;++d) {
                unsigned i=(r*heads+h)*128+8*(d/2)+2*t+d%2;
                q[i]=weight::scalar_float::bf16_round(o[d/2][2*u+d%2]/sum/(1.F+expf(-gate[i])));
            }
        }
    }
}

// Split by key position, independently of verify width. Each warp keeps a
// normalized exponent origin and four unnormalized value sums per lane.
// A second CTA merges the partials in fixed order. The changed reduction
// order is restricted to the experimental tensor arithmetic.
inline constexpr unsigned kv_splits=128;
struct alignas(16) PartialAttention {
    float value[128], peak, denom;
};

// Consecutive heads in a GQA group visit exactly the same KV entries.
// Keep their independent online sums while sharing the loads and ring index.
template<unsigned Heads>
__global__ void split_keys(const float* q, const __half* cache, const unsigned* start,
                           unsigned capacity, unsigned window, unsigned kv, unsigned noncausal,
                           PartialAttention* partial) {
    unsigned h=blockIdx.x*Heads, r=blockIdx.y, t=threadIdx.x%32, split=4*blockIdx.z+threadIdx.x/32;
    unsigned pos=*start+r, last=noncausal ? *start+noncausal-1 : pos;
    unsigned first=window && pos>=window ? pos+1-window : 0;
    unsigned head=r*gridDim.x*Heads+h;
    float a[Heads][4], acc[Heads][4]{}, peak[Heads], denom[Heads]{};
#pragma unroll
    for (unsigned u=0;u<Heads;++u) {
        peak[u]=-1e30F;
#pragma unroll
        for (unsigned d=0;d<4;++d) a[u][d]=q[(head+u)*128+t+32*d];
    }
    unsigned slot=(first+split)%capacity;
    unsigned group=h/(gridDim.x*Heads/kv);
    for (unsigned key=first+split;key<=last;key+=kv_splits) {
        unsigned j=(slot*kv+group)*256+t;
#pragma unroll
        for (unsigned u=0;u<Heads;++u)
            exec::dense_step::accumulate_kv(a[u],cache+j,acc[u],peak[u],denom[u]);
        slot+=kv_splits;
        if (slot>=capacity) slot-=capacity;
        if (capacity<kv_splits) slot=(key+kv_splits)%capacity;
    }
#pragma unroll
    for (unsigned u=0;u<Heads;++u) {
        auto& out=partial[(head+u)*kv_splits+split];
#pragma unroll
        for (unsigned d=0;d<4;++d) out.value[t+32*d]=acc[u][d];
        if (!t) {
            out.peak=peak[u];
            out.denom=denom[u];
        }
    }
}

__global__ void merge_keys(float* q, const float* gate, const PartialAttention* partial) {
    __shared__ float factor[kv_splits], tmp[kv_splits];
    unsigned t=threadIdx.x, i=blockIdx.x*128+t;
    auto p=partial+blockIdx.x*kv_splits;
    float peak=p[t].peak, denom=p[t].denom;
    tmp[t]=peak;
    __syncthreads();
    for (unsigned d=kv_splits/2;d;d/=2) {
        if (t<d) tmp[t]=fmaxf(tmp[t],tmp[t+d]);
        __syncthreads();
    }
    float scale=expf(peak-tmp[0]);
    __syncthreads();
    factor[t]=scale;
    tmp[t]=scale*denom;
    __syncthreads();
    for (unsigned d=kv_splits/2;d;d/=2) {
        if (t<d) tmp[t]+=tmp[t+d];
        __syncthreads();
    }
    float sum=0;
#pragma unroll 8
    for (unsigned j=0;j<kv_splits;++j) sum+=p[j].value[t]*factor[j];
    q[i]=weight::scalar_float::bf16_round(sum/tmp[0]/(gate ? 1.F+expf(-gate[i]) : 1.F));
}

inline void split_attention(float* q, const float* gate, const __half* cache, const unsigned* start,
                            unsigned capacity, unsigned window, unsigned heads, unsigned kv,
                            unsigned rows, unsigned noncausal, PartialAttention* partial, cudaStream_t stream) {
    if (rows>=8 && heads%(4*kv)==0)
        split_keys<4><<<dim3(heads/4,rows,kv_splits/4),128,0,stream>>>(
            q,cache,start,capacity,window,kv,noncausal,partial);
    else split_keys<1><<<dim3(heads,rows,kv_splits/4),128,0,stream>>>(
        q,cache,start,capacity,window,kv,noncausal,partial);
    merge_keys<<<heads*rows,128,0,stream>>>(q,gate,partial);
}

template<unsigned Heads=1>
__global__ void split_keys_batched(const float* q, const __half* cache,
                                   const exec::dense_step::RowPos* rows, std::size_t slot_stride,
                                   unsigned capacity, unsigned window, unsigned kv,
                                   PartialAttention* partial) {
    unsigned h=blockIdx.x*Heads, r=blockIdx.y, t=threadIdx.x%32, split=4*blockIdx.z+threadIdx.x/32;
    const auto rp=rows[r];
    unsigned pos=rp.pos, last=rp.end ? rp.end-1 : pos;
    unsigned first=window && pos>=window ? pos+1-window : 0;
    const __half* slot_cache=cache+std::size_t{rp.slot}*slot_stride;
    unsigned head=r*gridDim.x*Heads+h;
    float a[Heads][4], acc[Heads][4]{}, peak[Heads], denom[Heads]{};
#pragma unroll
    for (unsigned u=0;u<Heads;++u) {
        peak[u]=-1e30F;
#pragma unroll
        for (unsigned d=0;d<4;++d) a[u][d]=q[(head+u)*128+t+32*d];
    }
    unsigned slot=(first+split)%capacity;
    unsigned group=h/(gridDim.x*Heads/kv);
    for (unsigned key=first+split;key<=last;key+=kv_splits) {
        std::size_t j=std::size_t{(slot*kv+group)*256+t};
#pragma unroll
        for (unsigned u=0;u<Heads;++u)
            exec::dense_step::accumulate_kv(a[u],slot_cache+j,acc[u],peak[u],denom[u]);
        slot+=kv_splits;
        if (slot>=capacity) slot-=capacity;
        if (capacity<kv_splits) slot=(key+kv_splits)%capacity;
    }
#pragma unroll
    for (unsigned u=0;u<Heads;++u) {
        auto& out=partial[(head+u)*kv_splits+split];
#pragma unroll
        for (unsigned d=0;d<4;++d) out.value[t+32*d]=acc[u][d];
        if (!t) {
            out.peak=peak[u];
            out.denom=denom[u];
        }
    }
}

inline void split_attention_batched(float* q, const float* gate, const __half* cache,
                                    const exec::dense_step::RowPos* rows, std::size_t slot_stride,
                                    unsigned capacity, unsigned window, unsigned heads, unsigned kv,
                                    unsigned total_rows, PartialAttention* partial, cudaStream_t stream) {
    if (total_rows>=8 && heads%(4*kv)==0)
        split_keys_batched<4><<<dim3(heads/4,total_rows,kv_splits/4),128,0,stream>>>(
            q,cache,rows,slot_stride,capacity,window,kv,partial);
    else
        split_keys_batched<1><<<dim3(heads,total_rows,kv_splits/4),128,0,stream>>>(
            q,cache,rows,slot_stride,capacity,window,kv,partial);
    merge_keys<<<heads*total_rows,128,0,stream>>>(q,gate,partial);
}
} // namespace strix::cuda::core::sm120
