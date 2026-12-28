#pragma once
#include "packed_four_rows.cuh"
#include "fractional_rows.cuh"
#include "../../ptx.cuh"

namespace strix::cuda::core::nvfp4::sm120 {
// Eight lanes per scale group, with two adjacent values per lane. Keep
// the scalar quantizer's thresholds, ties and lower scale bound.
static __global__ void pack_groups(const float* input, unsigned char* packed, unsigned char* blocks,
                                   unsigned pairs, float global) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=pairs) return;
    float2 v=reinterpret_cast<const float2*>(input)[i];
    float peak=fmaxf(fabsf(v.x),fabsf(v.y));
    for (unsigned d=4;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffU,peak,d,8));
    namespace fp=weight::scalar_float;
    auto code=fp::e4m3_encode(fminf(448.F,fmaxf(peak/(6*global),0x1p-9F)));
    float scale=global*fp::e4m3(code);
    if (i%8==0) blocks[i/8]=code;
    packed[i]=fp::e2m1_encode_scaled(v.x,scale)|(fp::e2m1_encode_scaled(v.y,scale)<<4);
}

// Fused SwiGLU + NVFP4 group packing in a single pass (zero write/read of intermediate gate).
// Bitwise identical to op::swiglu + pack_groups.
static __global__ void swiglu_pack_groups(const float* __restrict__ gate,
                                          const float* __restrict__ up,
                                          unsigned char* __restrict__ packed,
                                          unsigned char* __restrict__ blocks,
                                          unsigned pairs, float global) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=pairs) return;
    namespace fp=weight::scalar_float;
    float2 g=reinterpret_cast<const float2*>(gate)[i];
    float2 u=reinterpret_cast<const float2*>(up)[i];
    float vx=fp::bf16_round(g.x/(1.F+expf(-g.x))*u.x);
    float vy=fp::bf16_round(g.y/(1.F+expf(-g.y))*u.y);
    float peak=fmaxf(fabsf(vx),fabsf(vy));
    for (unsigned d=4;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffU,peak,d,8));
    auto code=fp::e4m3_encode(fminf(448.F,fmaxf(peak/(6*global),0x1p-9F)));
    float scale=global*fp::e4m3(code);
    if (i%8==0) blocks[i/8]=code;
    packed[i]=fp::e2m1_encode_scaled(vx,scale)|(fp::e2m1_encode_scaled(vy,scale)<<4);
}

// Fused pre-RMSNorm + NVFP4 pack_groups (1 CTA/row, 256 threads).
// Preserves op::norm's exact visit_row(batch=8) reduction order; bitwise identical to op::norm + pack_groups.
static __global__ void norm_pack_groups(const float* __restrict__ x,
                                        const unsigned short* __restrict__ weights,
                                        unsigned width, float eps,
                                        unsigned char* __restrict__ packed,
                                        unsigned char* __restrict__ blocks,
                                        float global) {
    __shared__ float sum[256];
    namespace fp=weight::scalar_float;
    const unsigned t=threadIdx.x, base=blockIdx.x*width;
    float s=0.F;
    unsigned j=t;
    for (; j+7U*256U<width; j+=8U*256U) {
        float vals[8];
#pragma unroll
        for (unsigned k=0;k<8;++k) vals[k]=x[base+j+k*256U];
#pragma unroll
        for (unsigned k=0;k<8;++k) s+=vals[k]*vals[k];
    }
    for (; j<width; j+=256U) { float v=x[base+j]; s+=v*v; }
    sum[t]=s;
    __syncthreads();
    for (unsigned d=128U; d>=32U; d>>=1) {
        if (t<d) sum[t]+=sum[t+d];
        __syncthreads();
    }
    if (t<32U) {
        float v=sum[t];
        for (unsigned d=16U; d; d>>=1) v+=__shfl_down_sync(0xffffffffU, v, d);
        if (!t) sum[0]=v;
    }
    __syncthreads();
    const float inv=1.F/sqrtf(sum[0]/width+eps);
    const unsigned pairs=width>>1U;
    const float2* x2=reinterpret_cast<const float2*>(x+base);
    unsigned char* dst_p=packed+std::size_t{blockIdx.x}*pairs;
    unsigned char* dst_b=blocks+std::size_t{blockIdx.x}*(width>>4U);
    for (unsigned i=t; i<pairs; i+=256U) {
        float2 xv=x2[i];
        float w0=fp::u2f(unsigned(weights[2U*i])<<16)+1.F;
        float w1=fp::u2f(unsigned(weights[2U*i+1U])<<16)+1.F;
        float vx=fp::bf16_round(xv.x*inv*w0);
        float vy=fp::bf16_round(xv.y*inv*w1);
        float peak=fmaxf(fabsf(vx),fabsf(vy));
        for (unsigned d=4;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffU,peak,d,8));
        auto code=fp::e4m3_encode(fminf(448.F,fmaxf(peak/(6*global),0x1p-9F)));
        float scale=global*fp::e4m3(code);
        if ((i&7U)==0U) dst_b[i>>3U]=code;
        dst_p[i]=fp::e2m1_encode_scaled(vx,scale)|(fp::e2m1_encode_scaled(vy,scale)<<4);
    }
}

// Fused post-norm residual update + next pre-norm + NVFP4 pack_groups (1 CTA/row, 256 threads).
// Preserves op::norm_residual_prenorm's exact visit_row(batch=8) reduction order.
// Bitwise identical to op::norm(post) + op::norm(pre) + pack_groups.
static __global__ void norm_residual_prenorm_pack_groups(const float* __restrict__ y,
                                                         float* __restrict__ x,
                                                         const unsigned short* __restrict__ w_post,
                                                         const unsigned short* __restrict__ w_pre,
                                                         unsigned width, float eps_post, float eps_pre,
                                                         unsigned char* __restrict__ packed,
                                                         unsigned char* __restrict__ blocks,
                                                         float global) {
    __shared__ float smem[256];
    namespace fp=weight::scalar_float;
    const unsigned t=threadIdx.x, base=blockIdx.x*width;
    float s1=0.F;
    unsigned j=t;
    for (; j+7U*256U<width; j+=8U*256U) {
        float vals[8];
#pragma unroll
        for (unsigned k=0;k<8;++k) vals[k]=y[base+j+k*256U];
#pragma unroll
        for (unsigned k=0;k<8;++k) s1+=vals[k]*vals[k];
    }
    for (; j<width; j+=256U) { float v=y[base+j]; s1+=v*v; }
    smem[t]=s1;
    __syncthreads();
    for (unsigned d=128U; d>=32U; d>>=1) {
        if (t<d) smem[t]+=smem[t+d];
        __syncthreads();
    }
    if (t<32U) {
        float v=smem[t];
        for (unsigned d=16U; d; d>>=1) v+=__shfl_down_sync(0xffffffffU, v, d);
        if (!t) smem[0]=v;
    }
    __syncthreads();
    const float inv1=1.F/sqrtf(smem[0]/width+eps_post);
    float s2=0.F;
    j=t;
    for (; j+7U*256U<width; j+=8U*256U) {
        float vy[8], vw[8], vx[8];
#pragma unroll
        for (unsigned k=0;k<8;++k) {
            unsigned idx=j+k*256U;
            vy[k]=y[base+idx];
            vw[k]=fp::u2f(unsigned(w_post[idx])<<16)+1.F;
            vx[k]=x[base+idx];
        }
#pragma unroll
        for (unsigned k=0;k<8;++k) {
            float xn=fp::bf16_round(vx[k]+fp::bf16_round(vy[k]*inv1*vw[k]));
            x[base+j+k*256U]=xn;
            s2+=xn*xn;
        }
    }
    for (; j<width; j+=256U) {
        float vw=fp::u2f(unsigned(w_post[j])<<16)+1.F;
        float xn=fp::bf16_round(x[base+j]+fp::bf16_round(y[base+j]*inv1*vw));
        x[base+j]=xn;
        s2+=xn*xn;
    }
    __syncthreads();
    smem[t]=s2;
    __syncthreads();
    for (unsigned d=128U; d>=32U; d>>=1) {
        if (t<d) smem[t]+=smem[t+d];
        __syncthreads();
    }
    if (t<32U) {
        float v=smem[t];
        for (unsigned d=16U; d; d>>=1) v+=__shfl_down_sync(0xffffffffU, v, d);
        if (!t) smem[0]=v;
    }
    __syncthreads();
    const float inv2=1.F/sqrtf(smem[0]/width+eps_pre);
    const unsigned pairs=width>>1U;
    const float2* x2=reinterpret_cast<const float2*>(x+base);
    unsigned char* dst_p=packed+std::size_t{blockIdx.x}*pairs;
    unsigned char* dst_b=blocks+std::size_t{blockIdx.x}*(width>>4U);
    for (unsigned i=t; i<pairs; i+=256U) {
        float2 xv=x2[i];
        float w0=fp::u2f(unsigned(w_pre[2U*i])<<16)+1.F;
        float w1=fp::u2f(unsigned(w_pre[2U*i+1U])<<16)+1.F;
        float vx=fp::bf16_round(xv.x*inv2*w0);
        float vy=fp::bf16_round(xv.y*inv2*w1);
        float peak=fmaxf(fabsf(vx),fabsf(vy));
        for (unsigned d=4;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffU,peak,d,8));
        auto code=fp::e4m3_encode(fminf(448.F,fmaxf(peak/(6*global),0x1p-9F)));
        float scale=global*fp::e4m3(code);
        if ((i&7U)==0U) dst_b[i>>3U]=code;
        dst_p[i]=fp::e2m1_encode_scaled(vx,scale)|(fp::e2m1_encode_scaled(vy,scale)<<4);
    }
}

// 128 channels x 64 rows. Each warp retains eight m16n8 accumulators.
// Pad the packed rows by 16 bytes so eight quad loads span all banks.
template<bool Nv>
struct alignas(16) FourStage {
    unsigned w[128][12];
    unsigned x[64][Nv ? 12 : 36];
    unsigned ws[Nv ? 128 : 1], xs[Nv ? 64 : 1];
};

// Full tiles only. K64 never crosses an INT4 group or a split panel.
template<bool Nv>
__global__ void four_prefill(const unsigned* codes, const void* scales, const __half* offsets,
                             const void* input, const unsigned* blocks, float* output,
                             unsigned width, unsigned panel, float global) {
    __shared__ __align__(16) FourStage<Nv> buf[2];
    unsigned id=threadIdx.x, n=gridDim.x*128, col=blockIdx.x*128, row=blockIdx.y*64;
    unsigned g=id%32/4, t=id%4, a=id/32*16+g;
    float d[8][4]{};
    auto stage=[&](unsigned j) {
        auto& s=buf[j%2];
        unsigned channel=col+id/2;
        unsigned wi;
        if constexpr (Nv) wi=channel*width+64*j;
        else wi=((64*j/panel)*n+channel)*panel+64*j%panel;
        ptx::cp_async16(s.w[id/2]+4*(id%2),codes+wi/8+4*(id%2));
        if constexpr (Nv) {
            if (id<128) {
                ptx::cp_async16(s.x[id/2]+4*(id%2),static_cast<const unsigned*>(input)
                                +(row+id/2)*(width/8)+8*j+4*(id%2));
                ptx::cp_async4(s.ws+id,static_cast<const unsigned*>(scales)+(col+id)*(width/64)+j);
            }
            if (id<64) ptx::cp_async4(s.xs+id,blocks+(row+id)*(width/64)+j);
        } else {
#pragma unroll
            for (unsigned r=0;r<64;r+=16) {
                auto src=static_cast<const float*>(input)+(row+r+id/16)*width+64*j;
                float4 v=reinterpret_cast<const float4*>(src)[id%16];
                auto dst=s.x[r+id/16]+2*(id%16);
                dst[0]=bf_pair(v.x,v.y);
                dst[1]=bf_pair(v.z,v.w);
            }
        }
        ptx::cp_async_commit();
    };
    stage(0);
    for (unsigned j=0;j<width/64;++j) {
        if (j+1<width/64) stage(j+1);
        else ptx::cp_async_commit();
        ptx::cp_async_wait<1>();
        __syncthreads();
        auto& s=buf[j%2];
        if constexpr (Nv) {
#pragma unroll
            for (unsigned u=0;u<8;++u) {
                auto x=s.x[8*u+g];
                mma_detail::m16n8k64(d[u],s.w[a][t],s.w[a+8][t],s.w[a][t+4],s.w[a+8][t+4],
                                     x[t],x[t+4],s.ws[a+8*(t%2)],s.xs[8*u+g]);
            }
        } else {
            unsigned group=((64*j/panel)*n+col+a)*(panel/256)+(64*j%panel)/256;
            auto pair=[&](unsigned h,unsigned k) {
                unsigned i=group+h*(panel/256);
                float scale=__half2float(static_cast<const __half*>(scales)[i]);
                float off=__half2float(offsets[i]);
                unsigned v=s.w[a+h][k]>>(8*t);
                return bf_pair((float(v&15)+off)*scale,(float((v>>4)&15)+off)*scale);
            };
#pragma unroll
            for (unsigned k=0;k<8;k+=2) {
                unsigned w0=pair(0,k),w1=pair(8,k),w2=pair(0,k+1),w3=pair(8,k+1);
#pragma unroll
                for (unsigned u=0;u<8;++u) {
                    auto x=s.x[8*u+g]+4*k+t;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(d[u][0]), "+f"(d[u][1]), "+f"(d[u][2]), "+f"(d[u][3])
                                 : "r"(w0),"r"(w1),"r"(w2),"r"(w3),"r"(x[0]),"r"(x[4]));
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned u=0;u<8;++u) {
#pragma unroll
        for (unsigned i=0;i<4;++i)
            output[(row+8*u+2*t+i%2)*n+col+a+8*(i/2)]=weight::scalar_float::bf16_round(d[u][i]*global);
    }
}

template<bool Nv>
inline void project_four(const unsigned* codes, const void* scales, const __half* offsets,
                         const void* input, const unsigned* blocks, float* output,
                         unsigned n, unsigned width, unsigned rows, unsigned parts,
                         float global, cudaStream_t stream) {
    if (rows%64==0 && n%128==0) {
        four_prefill<Nv><<<dim3(n/128,rows/64),256,0,stream>>>(
            codes,scales,offsets,input,blocks,output,width,width/parts,global);
    } else if constexpr (Nv) {
        auto launch=[&]<unsigned F,bool Stream=false,unsigned Warps=4,unsigned SplitK=1>() {
            constexpr unsigned Groups=Warps/SplitK;
            packed_rows<F,Stream,Warps,SplitK><<<dim3(n/(16*Groups),(rows+8*F-1)/(8*F)),32*Warps,0,stream>>>(
                codes,static_cast<const unsigned*>(scales),static_cast<const unsigned*>(input),
                blocks,output,width,rows,global);
        };
        const unsigned k_tiles=width/256;
        if (width%256==0 && n<=512 && k_tiles>=8) {
            if (rows>24) launch.template operator()<4,true,8,8>();
            else if (rows>16) launch.template operator()<3,true,8,8>();
            else if (rows>8) launch.template operator()<2,true,8,8>();
            else launch.template operator()<1,true,8,8>();
        } else if (width%256==0 && n<=8192 && k_tiles>=8) {
            if (rows>24) launch.template operator()<4,true,4,4>();
            else if (rows>16) launch.template operator()<3,true,4,4>();
            else if (rows>8) launch.template operator()<2,true,4,4>();
            else launch.template operator()<1,true,4,4>();
        } else if (width%256==0 && n<=24576 && k_tiles>=8) {
            if (rows>24) launch.template operator()<4,true,4,2>();
            else if (rows>16) launch.template operator()<3,true,4,2>();
            else if (rows>8) launch.template operator()<2,true,4,2>();
            else launch.template operator()<1,true,4,2>();
        } else if (width%256==0 && rows>24) launch.template operator()<4,true>();
        else if (width%256==0 && rows>16) launch.template operator()<3,true>();
        else if (rows>16) launch.template operator()<4>();
        else if (width%256==0 && n<=1024) {
            if (rows>8) launch.template operator()<2,true,1>();
            else launch.template operator()<1,true,1>();
        } else if (width%256==0 && rows>8) launch.template operator()<2,true>();
        else if (width%256==0) launch.template operator()<1,true>();
        else if (rows>8) launch.template operator()<2>();
        else launch.template operator()<1>();
    } else {
        // The transposed warp exposes twice as many independent warps
        // for small grids. Wider projections benefit from weight reuse.
        auto launch=[&]<unsigned F,bool Transpose=false,bool Prefetch=false>() {
            constexpr unsigned channels=Transpose?32:64;
            fractional_rows<F,Transpose,Prefetch><<<dim3(n/channels,(rows+8*F-1)/(8*F)),128,0,stream>>>(
                reinterpret_cast<const unsigned char*>(codes),static_cast<const __half*>(scales),
                offsets,static_cast<const float*>(input),output,width,rows,parts);
        };
        if (rows<=8 && n>8192) launch.template operator()<1,false,true>();
        else if (rows==1) launch.template operator()<1,true,true>();
        else if (rows<=8) launch.template operator()<1>();
        else if (n<=8192) launch.template operator()<2,true>();
        else launch.template operator()<2>();
    }
}
} // namespace strix::cuda::core::nvfp4::sm120
