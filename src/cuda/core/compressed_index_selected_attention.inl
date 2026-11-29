// One CTA per query/chunk, all 64 heads share each gathered latent tile.
// QK uses eight warp-level 16x16x16 products; PV uses sixteen warps,
// each retaining 16x128 FP32 outputs in registers across the online loop.
// Selected keys are split into fixed 256-key chunks; combine visits chunks
// in ascending order. No atomics, whole-prefix scores or expanded K/V.
struct __align__(32) AttentionShared {
    // Padding avoids shared-bank conflicts in both HMMA operand layouts.
    BF latent[32*520],prob[64*40];
    float score[68*32],m[64],den[64],alpha[64];
};
__global__ void attention_queries(const float* qt,U16* out,unsigned rows) {
    auto i=std::size_t(blockIdx.x)*256+threadIdx.x;
    if(i<std::size_t(rows)*64*512)out[i]=tobf(qt[i]);
}
__device__ unsigned pair_bf(const BF* p,unsigned stride=1) {
    return unsigned(__bfloat16_as_ushort(p[0]))|(unsigned(__bfloat16_as_ushort(p[stride]))<<16);
}
__device__ void mma_pv(float (&c)[4],unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__global__ __launch_bounds__(512) void sparse_mma(DsaState st,const U32* tokens,const U32* counts,const U16* qt,
                                                float* partial,float* stats) {
    extern __shared__ __align__(32) unsigned char storage[];
    auto& sh=*reinterpret_cast<AttentionShared*>(storage);
    unsigned r=blockIdx.x,split=blockIdx.y,tid=threadIdx.x,l=tid%32,warp=tid/32;
    unsigned begin=split*dsa_chunk,end=min(begin+dsa_chunk,counts[r]);
    // Empty splits are never read by combine.
    if(begin>=end)return;
    unsigned hg=warp/4,dc=(warp%4)*128,g=l/4,t=l%4;
    float out[16][4]{};
    if(tid<64){sh.m[tid]=-CUDART_INF_F;sh.den[tid]=0;}__syncthreads();
    for(unsigned base=begin;base<end;base+=32){
        // Direct 16-byte async copies: BF16 state is already the MMA operand.
        // src-size=0 zero-fills masked keys without accessing a future row.
        for(unsigned j=tid;j<32*64;j+=512){
            unsigned key=base+j/64,d=(j%64)*8;
            unsigned tok=key<end?tokens[std::size_t(r)*dsa_max_tokens+key]:0;
            unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(sh.latent+(j/64)*520+d));
            const U16* src=st.latent+std::size_t(tok)*512+d;
            unsigned bytes=key<end?16:0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(dst),"l"(src),"r"(bytes));
        }
        asm volatile("cp.async.commit_group;"::);
        asm volatile("cp.async.wait_group 0;"::);
        __syncthreads();
        if(warp<8){
            wmma::fragment<wmma::matrix_a,16,16,16,BF,wmma::row_major> af;
            wmma::fragment<wmma::matrix_b,16,16,16,BF,wmma::col_major> bf0;
            wmma::fragment<wmma::accumulator,16,16,16,float> cf;
            wmma::fill_fragment(cf,0.f);
            unsigned head=(warp/2)*16,key=(warp%2)*16;
            for(unsigned k=0;k<512;k+=16){
                wmma::load_matrix_sync(af,reinterpret_cast<const BF*>(qt)+(std::size_t(r)*64+head)*512+k,512);
                wmma::load_matrix_sync(bf0,sh.latent+key*520+k,520);
                wmma::mma_sync(cf,af,bf0,cf);
            }
            wmma::store_matrix_sync(sh.score+head+key*68,cf,68,wmma::mem_col_major);
        }
        __syncthreads();
        // Eight lanes/head; four exponents/lane. The XOR max/sum trees
        // have fixed offsets 4,2,1 and never cross a head boundary.
        unsigned h=tid/8,l8=tid%8;float mx=-CUDART_INF_F;
        #pragma unroll
        for(unsigned j=0;j<4;++j){unsigned key=l8+j*8;
            if(base+key<end)mx=fmaxf(mx,sh.score[key*68+h]*0.0625f);
        }
        for(unsigned off=4;off;off/=2)mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,off,8));
        float m=fmaxf(sh.m[h],mx),alpha=declared_exp(sh.m[h]-m),sum=0;
        #pragma unroll
        for(unsigned j=0;j<4;++j){unsigned key=l8+j*8;
            float p=base+key<end?declared_exp(sh.score[key*68+h]*0.0625f-m):0;
            sum=__fadd_rn(sum,p);sh.prob[h*40+key]=__float2bfloat16_rn(p);
        }
        for(unsigned off=4;off;off/=2)sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffff,sum,off,8));
        if(l8==0){sh.m[h]=m;sh.den[h]=__fmaf_rn(sh.den[h],alpha,sum);sh.alpha[h]=alpha;}
        __syncthreads();
        float a0=sh.alpha[hg*16+g],a1=sh.alpha[hg*16+g+8];
        #pragma unroll
        for(unsigned col=0;col<16;++col){
            out[col][0]*=a0;out[col][1]*=a0;out[col][2]*=a1;out[col][3]*=a1;
        }
        #pragma unroll
        for(unsigned k=0;k<32;k+=16){
            const BF* pa=sh.prob+hg*16*40+g*40+k+2*t;
            unsigned aa0=pair_bf(pa),aa1=pair_bf(pa+8*40),aa2=pair_bf(pa+8),aa3=pair_bf(pa+8*40+8);
            #pragma unroll
            for(unsigned col=0;col<16;++col){
                const BF* pb=sh.latent+(k+2*t)*520+dc+col*8+g;
                mma_pv(out[col],aa0,aa1,aa2,aa3,pair_bf(pb,520),pair_bf(pb+8*520,520));
            }
        }
        __syncthreads();
    }
    auto slot=(std::size_t(r)*dsa_splits+split)*64;
    if(tid<64){stats[(slot+tid)*2]=sh.m[tid];stats[(slot+tid)*2+1]=sh.den[tid];}
    #pragma unroll
    for(unsigned col=0;col<16;++col){
        unsigned d=dc+col*8+2*t;
        partial[(slot+hg*16+g)*512+d]=out[col][0];
        partial[(slot+hg*16+g)*512+d+1]=out[col][1];
        partial[(slot+hg*16+g+8)*512+d]=out[col][2];
        partial[(slot+hg*16+g+8)*512+d+1]=out[col][3];
    }
}
__global__ void sparse_combine(const U32* counts,const float* partial,const float* stats,float* ob,unsigned* flag) {
    __shared__ float alpha[dsa_splits][16],beta[dsa_splits][16],denom[16];
    unsigned r=blockIdx.x,h0=blockIdx.y*16,tid=threadIdx.x,splits=(counts[r]+dsa_chunk-1)/dsa_chunk;
    // Softmax statistics are shared across all 512 value channels of a head.
    if(tid<16){float m=-CUDART_INF_F,den=0;
        for(unsigned s=0;s<splits;++s){auto at=(std::size_t(r)*dsa_splits+s)*64+h0+tid;
            float sm=stats[at*2],next=fmaxf(m,sm),a=declared_exp(m-next),b=declared_exp(sm-next);
            alpha[s][tid]=a;beta[s][tid]=b;den=__fmaf_rn(stats[at*2+1],b,den*a);m=next;
        }
        denom[tid]=den;
    }
    __syncthreads();
    for(unsigned j=tid;j<16*512;j+=256){unsigned h=j/512,d=j%512;float v=0;
        for(unsigned s=0;s<splits;++s){auto at=(std::size_t(r)*dsa_splits+s)*64+h0+h;
            v=__fmaf_rn(partial[at*512+d],beta[s][h],v*alpha[s][h]);
        }
        v/=denom[h];finite(v,flag);ob[(std::size_t(r)*64+h0+h)*512+d]=v;
    }
}
// Independent scalar-FMA reference: chronological score chain and online
// softmax. First stage one lane/key, second stage one lane/latent channel.
__global__ void sparse_reference_scores(DsaState st,const U32* tokens,const U32* counts,const float* qt,float* scores) {
    unsigned r=blockIdx.x,h=blockIdx.y,l=threadIdx.x,n=counts[r];
    for(unsigned j=l;j<n;j+=256){float v=0;unsigned tok=tokens[std::size_t(r)*dsa_max_tokens+j];
        for(unsigned k=0;k<512;++k)v=__fmaf_rn(qt[(std::size_t(r)*64+h)*512+k],bf(st.latent[std::size_t(tok)*512+k]),v);
        scores[(std::size_t(r)*64+h)*dsa_max_tokens+j]=v*0.0625f;}
}
__global__ void sparse_reference_pv(DsaState st,const U32* tokens,const U32* counts,const float* scores,float* ob,unsigned* flag) {
    unsigned r=blockIdx.x,h=blockIdx.y,d=threadIdx.x,n=counts[r];float m=-CUDART_INF_F,den=0,v=0;
    for(unsigned j=0;j<n;++j){float score=scores[(std::size_t(r)*64+h)*dsa_max_tokens+j],next=fmaxf(m,score),alpha=declared_exp(m-next),p=declared_exp(score-next);
        v=__fmaf_rn(p,bf(st.latent[std::size_t(tokens[std::size_t(r)*dsa_max_tokens+j])*512+d]),v*alpha);den=__fmaf_rn(den,alpha,p);m=next;}
    v/=den;finite(v,flag);ob[(std::size_t(r)*64+h)*512+d]=v;
}
