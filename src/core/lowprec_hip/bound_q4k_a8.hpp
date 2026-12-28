#pragma once

// Included after the routed A8 view and dot-product traits.

// iu8 WMMA forms of project_quantized_prefill/down_prefill, bit-identical to them. A CSR batch holds at
// most 16 assignments of one expert: the M = 16 rows of v_wmma_i32_16x16x16_iu8 (rows past the
// batch are zero codes, their D elements are never stored and skip the epilogue in pairs). Per
// 32-value group, two WMMAs (K = 16 + 16) on an accumulator of 0x4b400000 give the exact int32
// group dot r of every (row, output) as the bits of 1.5*2^23 + r (|r| < 2^22), so one exact
// FP32 subtraction yields float(r); the epilogue then runs the incumbent per-lane expressions
// on (row, output) elements: gate/up u = d*float(sc*r) with float(sc*r) = float(sc)*float(r)
// (exact, |sc*r| < 2^24), v = dm*float(m*s) likewise, (e0*(u0-v0) + e1*(u1-v1)) added to the
// accumulator of pair p in ascending K blocks, and the lanes' tree (acc0+acc1)+(acc2+acc3);
// down d*float(r) (+ m*float(sum)), times the delta, added to the accumulator of group%4 in
// ascending groups, same tree. Q4_K/Q5_K nibbles (plus the Q5 high bit) and Q5_1 u5 codes are
// unsigned 0..31, Q8_0 signed: all exact as signed int8 operands. Layouts (wave32): A lane
// i%16 = row i, B lane i%16 = output i, D element e of lane l = (row 2e + l/16, output l%16);
// the upper half wave repeats A/B. The epilogue quantizer and the stores are project_quantized_prefill's.
typedef int wmma_v4i __attribute__((ext_vector_type(4)));
typedef int wmma_v8i __attribute__((ext_vector_type(8)));
struct __attribute__((aligned(4))) Dword4 { unsigned x,y,z,w; };
constexpr unsigned wmma_batch=16U;
constexpr int wmma_magic=0x4b400000;
__device__ __forceinline__ wmma_v4i operand(uint4 v) {
    return wmma_v4i{static_cast<int>(v.x),static_cast<int>(v.y),static_cast<int>(v.z),static_cast<int>(v.w)};
}
__device__ __forceinline__ wmma_v8i group_dot(wmma_v4i a0,wmma_v4i b0,wmma_v4i a1,wmma_v4i b1) {
    const wmma_v8i magic{wmma_magic,wmma_magic,wmma_magic,wmma_magic,wmma_magic,wmma_magic,wmma_magic,wmma_magic};
    const wmma_v8i c=STRIX_HIP_WMMA_IU8(true,a0,true,b0,magic,false);
    return STRIX_HIP_WMMA_IU8(true,a1,true,b1,c,false);
}
__device__ __forceinline__ float group_float(int bits){return __int_as_float(bits)-0x1.8p23F;}
// Row r of a batch at slot (r&1)*8 + r/2, so D element e of half h reads slot 8h + e.
__device__ __forceinline__ unsigned wmma_row_slot(unsigned r){return (r&1U)<<3U|r>>1U;}
template<unsigned Groups> struct WmmaRowsStage {
    wmma_v4i a[2U*Groups][wmma_batch]; // 16-value plane k of every row: codes [16k, 16k+16)
    float delta[Groups][wmma_batch];
    float sum[Groups][wmma_batch];  // float(int sum), exact
};
// Batch rows (row, slot) and their codes/deltas/sums into a stage; rows >= count are zero.
template<unsigned Groups,class Codes,class Deltas,class Sums>
__device__ __forceinline__ void wmma_stage_rows(WmmaRowsStage<Groups>& s,unsigned count,unsigned width,unsigned threads,
    const Codes& codes,const Deltas& deltas,const Sums& sums) {
    const unsigned planes=width/16U,groups=width/32U;
    for(unsigned item=threadIdx.x;item<wmma_batch*planes;item+=threads) {
        const unsigned a=item/planes,k=item%planes;
        wmma_v4i v{0,0,0,0};
        if(a<count)v=*reinterpret_cast<const wmma_v4i*>(codes(a)+16U*k);
        s.a[k][a]=v;
    }
    for(unsigned item=threadIdx.x;item<wmma_batch*groups;item+=threads) {
        const unsigned a=item/groups,g=item%groups,slot=wmma_row_slot(a);
        float e=0.0F,f=0.0F;
        if(a<count){e=deltas(a)[g];f=static_cast<float>(sums(a)[g]);}
        s.delta[g][slot]=e;s.sum[g][slot]=f;
    }
}
// x[e] = p[e], e < V (two 16-byte reads for V = 8).
template<unsigned V>
__device__ __forceinline__ void row_values(const float* p,float (&x)[8]) {
    const float4 lo=reinterpret_cast<const float4*>(p)[0];
    x[0]=lo.x;x[1]=lo.y;
    if constexpr(V>2U){x[2]=lo.z;x[3]=lo.w;}
    if constexpr(V>4U){const float4 hi=reinterpret_cast<const float4*>(p)[1];x[4]=hi.x;x[5]=hi.y;x[6]=hi.z;x[7]=hi.w;}
}
// The (row, output) elements e < V of one wave: four chain accumulators, folded at the end as the
// lanes' xor-2/xor-4 (gate/up) or xor-1/xor-2 (down) tree: (acc0+acc1)+(acc2+acc3).
// FP32 value of an fp16 scale (exact) behind an empty asm, so its products stay v_mul_f32 (the
// compiler would otherwise fold the conversion into every product as v_fma_mix_f32 with a -0
// addend: the same value, but not dual-issuable).
__device__ __forceinline__ float scale_f32(unsigned short bits) {
    float x=__half2float(__ushort_as_half(bits));
    __asm__("" : "+v"(x));
    return x;
}
template<unsigned V> struct Chains {
    float acc[4][8];
    __device__ Chains(){
#pragma unroll
        for(unsigned c=0;c<4U;++c)
#pragma unroll
            for(unsigned e=0;e<8U;++e)acc[c][e]=0.0F;
    }
    __device__ void fold(float (&out)[8]) const {
#pragma unroll
        for(unsigned e=0;e<V;++e){const float s01=acc[0][e]+acc[1][e],s23=acc[2][e]+acc[3][e];out[e]=s01+s23;}
    }
};
// One matrix (gate or up) of a wave: K blocks ascending, the four pairs p of a block in order,
// two block buffers in turn (the next block loads while one computes). Elements e < V only
// (rows 2e, 2e+1 of the batch); the WMMAs always cover all 16 rows.
template<bool Q5K,unsigned V,unsigned Groups>
__device__ __forceinline__ void gate_up_chains(const unsigned char* w,const WmmaRowsStage<Groups>& s,unsigned blocks,unsigned i,unsigned h,
    float (&out)[8]) {
    constexpr unsigned block_bytes=Q5K?176U:144U,qs_at=Q5K?48U:16U,mask=0x0f0f0f0fU;
    struct Block { uint4 hd,q[8],qh[2]; };
    const auto load=[&](unsigned b,Block& x) {
        const auto* packed=w+b*block_bytes;
        x.hd=*reinterpret_cast<const uint4*>(packed);
#pragma unroll
        for(unsigned k=0;k<8U;++k)x.q[k]=*reinterpret_cast<const uint4*>(packed+qs_at+16U*k);
        if constexpr(Q5K){x.qh[0]=*reinterpret_cast<const uint4*>(packed+16U);x.qh[1]=*reinterpret_cast<const uint4*>(packed+32U);}
    };
    Chains<V> chains;
    const auto step=[&](unsigned b,const Block& cur) {
        const float d=scale_f32(static_cast<unsigned short>(cur.hd.x&65535U));
        const float dm=scale_f32(static_cast<unsigned short>(cur.hd.x>>16U));
#pragma unroll
        for(unsigned p=0;p<4U;++p) {
            const unsigned g0=2U*p,g1=g0+1U;
            uint4 w0[2],w1[2];
#pragma unroll
            for(unsigned k=0;k<2U;++k) {
                const uint4 q=cur.q[2U*p+k];
                w0[k]={q.x&mask,q.y&mask,q.z&mask,q.w&mask};
                w1[k]={(q.x>>4U)&mask,(q.y>>4U)&mask,(q.z>>4U)&mask,(q.w>>4U)&mask};
                if constexpr(Q5K) {
                    const uint4 qh=cur.qh[k];
                    w0[k].x|=((qh.x>>g0)&0x01010101U)<<4U;w0[k].y|=((qh.y>>g0)&0x01010101U)<<4U;
                    w0[k].z|=((qh.z>>g0)&0x01010101U)<<4U;w0[k].w|=((qh.w>>g0)&0x01010101U)<<4U;
                    w1[k].x|=((qh.x>>g1)&0x01010101U)<<4U;w1[k].y|=((qh.y>>g1)&0x01010101U)<<4U;
                    w1[k].z|=((qh.z>>g1)&0x01010101U)<<4U;w1[k].w|=((qh.w>>g1)&0x01010101U)<<4U;
                }
            }
            const unsigned plane=16U*b+4U*p;
            const wmma_v8i r0=group_dot(s.a[plane][i],operand(w0[0]),s.a[plane+1U][i],operand(w0[1]));
            const wmma_v8i r1=group_dot(s.a[plane+2U][i],operand(w1[0]),s.a[plane+3U][i],operand(w1[1]));
            float e0[8],e1[8],s0[8],s1[8];
            row_values<V>(&s.delta[8U*b+g0][8U*h],e0);row_values<V>(&s.delta[8U*b+g1][8U*h],e1);
            row_values<V>(&s.sum[8U*b+g0][8U*h],s0);row_values<V>(&s.sum[8U*b+g1][8U*h],s1);
            const float sc0=static_cast<float>(factor(cur.hd,g0,false)),sc1=static_cast<float>(factor(cur.hd,g1,false));
            const float mn0=static_cast<float>(factor(cur.hd,g0,true)),mn1=static_cast<float>(factor(cur.hd,g1,true));
#pragma unroll
            for(unsigned e=0;e<V;++e) {
                const float i0=sc0*group_float(r0[e]),i1=sc1*group_float(r1[e]);
                const float j0=mn0*s0[e],j1=mn1*s1[e];
                const float u0=d*i0,v0=dm*j0,t0=u0-v0;
                const float u1=d*i1,v1=dm*j1,t1=u1-v1;
                const float c0=e0[e]*t0,c1=e1[e]*t1;
                const float pair=c0+c1;
                chains.acc[p][e]=chains.acc[p][e]+pair;
            }
        }
    };
    // Two block buffers in turn: block b + 1 loads while block b computes.
    Block x[2];
    load(0U,x[0]);
#pragma unroll 1
    for(unsigned b=0;b<blocks;b+=2U) {
        if(b+1U<blocks)load(b+1U,x[1]);
        step(b,x[0]);
        if(b+1U<blocks) {
            if(b+2U<blocks)load(b+2U,x[0]);
            step(b+1U,x[1]);
        }
    }
    chains.fold(out);
}
// The window prologue reports quantizer failures in the row status words;
// the strided prompt image has already folded its prologue into the summary.
template<class View>
__device__ __forceinline__ unsigned wmma_a8_status(const View& view) {
    unsigned status = view.csr.summary[0];
    if constexpr(requires { view.window_rows; })
        for(unsigned row = 0; row < view.window_rows; ++row) status |= *at(view.status, row);
    return status;
}

// Gate/up of one CSR batch (<= 16 assignments) for Waves/2 16-output tiles: wave w runs matrix
// w%2 (gate, up) of tile w/2. Grid x = batch, y = output tile.
template<bool Q5K,unsigned Waves,bool KQuantBatch=false,bool FloatDown=false,class View=PrefillRows>
__global__ __launch_bounds__(32U*Waves) void project_quantized_prefill_wmma(const unsigned char* gate,const unsigned char* up,View view,
    unsigned hidden,unsigned outputs,float swiglu_limit) {
    constexpr unsigned Outs=8U*Waves,Groups=max_hidden/32U;
    const auto& csr=view.csr;
    if((wmma_a8_status(view)&~projection_nonfinite)||blockIdx.x>=csr.summary[2])return;
    unsigned begin=csr.begins[blockIdx.x],count=csr.begins[blockIdx.x+1U]-begin;
    const unsigned expert=csr.experts[blockIdx.x];
    if constexpr(KQuantBatch) {
        const unsigned first=blockIdx.z*wmma_batch;
        if(first>=count)return;
        begin+=first;
        count=min(count-first,wmma_batch);
    }
    __shared__ union { WmmaRowsStage<Groups> s; float tile[2][wmma_batch][Outs]; } lds;
    __shared__ unsigned row_of[wmma_batch],slot_of[wmma_batch];
    if(threadIdx.x<wmma_batch&&threadIdx.x<count){row_of[threadIdx.x]=csr.rows[begin+threadIdx.x];slot_of[threadIdx.x]=csr.slots[begin+threadIdx.x];}
    __syncthreads();
    wmma_stage_rows<Groups>(lds.s,count,hidden,32U*Waves,[&](unsigned a){return at(view.codes,row_of[a]);},
        [&](unsigned a){return at(view.deltas,row_of[a]);},[&](unsigned a){return at(view.sums,row_of[a]);});
    __syncthreads();
    const unsigned lane=threadIdx.x&31U,wave=threadIdx.x/32U,i=lane&15U,h=lane>>4U,m=wave&1U,t=wave>>1U;
    const unsigned tile_base=blockIdx.y*Outs,out=tile_base+16U*t+i,blocks=hidden/256U,valid=(count+1U)/2U;
    constexpr unsigned block_bytes=Q5K?176U:144U;
    const auto* w=(m==0U?gate:up)+(static_cast<unsigned long long>(expert)*outputs+out)*blocks*block_bytes;
    float result[8]={};
    if(valid<=2U)gate_up_chains<Q5K,2U>(w,lds.s,blocks,i,h,result);
    else if(valid<=4U)gate_up_chains<Q5K,4U>(w,lds.s,blocks,i,h,result);
    else gate_up_chains<Q5K,8U>(w,lds.s,blocks,i,h,result);
    __syncthreads(); // every wave is done with the staged rows: the tile reuses them
#pragma unroll
    for(unsigned e=0;e<8U;++e)if(2U*e+h<count)lds.tile[m][2U*e+h][16U*t+i]=result[e];
    __syncthreads();
    // Serial down_activation_quantize (project_quantized_prefill's epilogue) for each staged (row, slot)
    // and 32-output group of the CTA, one wave per pair.
    constexpr unsigned Quads=Outs/32U;
    for(unsigned job=wave;job<count*Quads;job+=Waves) {
        const unsigned a=job/Quads,quad=job%Quads,tile_index=tile_base/32U+quad;
        const auto r=row_of[a],slot=slot_of[a];
        float* output=at(view.output,r);
        const unsigned feature=tile_index*32U+lane,at_slot=slot*2U*outputs+feature;
        const float g=lds.tile[0][a][32U*quad+lane],u=lds.tile[1][a][32U*quad+lane];
        const auto activated=[&] {
            if constexpr(KQuantBatch) {
                const auto clamped=strix::moe::swiglu_clamp(g,u,swiglu_limit);
                return (clamped.gate/(1.0F+expf(-clamped.gate)))*clamped.up;
            } else return (g/(1.0F+expf(-g)))*u;
        };
        const float hv=activated();
        if constexpr(requires { view.window_rows; }) {
            if(!view.quantize_down) {
                output[at_slot]=hv;
                output[at_slot+outputs]=u;
                if(!isfinite(g)||!isfinite(u)||!isfinite(hv)) atomicOr(at(view.status,r),projection_nonfinite);
                continue;
            }
        }
        if constexpr(FloatDown) {
            // The FP16 K-quant down consumes the activated FP32 row and its maximum magnitude.
            const bool bad=__ballot(!isfinite(g)||!isfinite(u)||!isfinite(hv))!=0;
            output[at_slot]=hv;
            float peak=fabsf(hv);
            for(int stride=16;stride!=0;stride/=2)peak=fmaxf(peak,strix::hip_wave32_dpp::xor32(peak,stride));
            if(lane==0) {
                if(bad){atomicOr(at(view.status,r),projection_nonfinite);atomicOr(csr.summary,projection_nonfinite);}
                else atomicMax(reinterpret_cast<unsigned*>(at(view.down_sums,r))+slot,__float_as_uint(peak));
            }
        } else {
            output[at_slot+outputs]=u;
            const unsigned bad=static_cast<unsigned>(__ballot(!isfinite(g)||!isfinite(u)||!isfinite(hv)));
            if(bad!=0) {
                output[at_slot]=g;
                if(lane==0) {
                    atomicOr(at(view.status,r),projection_nonfinite);
                    if constexpr(!requires { view.window_rows; }) atomicOr(csr.summary,projection_nonfinite);
                }
                continue;
            }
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
// Raw bytes of one down block for this lane's output (Q5_1: d|m, qh, qs; Q8_0: nine dwords from
// the block's dword-aligned start: rows hold an even block count, so an even block starts at its
// scale and an odd one two bytes before it).
template<bool Q51> struct DownBlock;
template<> struct DownBlock<true> { uint2 head; Dword4 qs; };
template<> struct DownBlock<false> { Dword4 lo,hi; unsigned last; };
template<bool Q51> __device__ __forceinline__ DownBlock<Q51> down_block(const unsigned char* row_weights,unsigned group) {
    if constexpr(Q51) {
        const auto* block=row_weights+group*24U;
        return {*reinterpret_cast<const uint2*>(block),*reinterpret_cast<const Dword4*>(block+8U)};
    } else {
        const auto* p=row_weights+((34U*group)&~3U);
        return {reinterpret_cast<const Dword4*>(p)[0],reinterpret_cast<const Dword4*>(p)[1],reinterpret_cast<const unsigned*>(p)[8]};
    }
}
// WMMA B operands (K halves) and scales of a down block; Q5_1 value k = nibble | qh bit k << 4.
template<bool Q51>
__device__ __forceinline__ void down_operands(const DownBlock<Q51>& x,unsigned group,wmma_v4i& b0,wmma_v4i& b1,float& d,float& m) {
    if constexpr(Q51) {
        const unsigned q[4]{x.qs.x,x.qs.y,x.qs.z,x.qs.w};
        unsigned lo[4],hi[4];
#pragma unroll
        for(unsigned k=0;k<4U;++k) {
            const unsigned l=(x.head.y>>(4U*k))&15U,u=(x.head.y>>(16U+4U*k))&15U;
            lo[k]=(q[k]&0x0f0f0f0fU)|((l*0x00204081U)&0x01010101U)<<4U;
            hi[k]=((q[k]>>4U)&0x0f0f0f0fU)|((u*0x00204081U)&0x01010101U)<<4U;
        }
        b0=wmma_v4i{static_cast<int>(lo[0]),static_cast<int>(lo[1]),static_cast<int>(lo[2]),static_cast<int>(lo[3])};
        b1=wmma_v4i{static_cast<int>(hi[0]),static_cast<int>(hi[1]),static_cast<int>(hi[2]),static_cast<int>(hi[3])};
        d=scale_f32(static_cast<unsigned short>(x.head.x&65535U));
        m=scale_f32(static_cast<unsigned short>(x.head.x>>16U));
    } else {
        const unsigned odd=group&1U,select=odd?0x07060504U:0x05040302U;
        const unsigned q[9]{x.lo.x,x.lo.y,x.lo.z,x.lo.w,x.hi.x,x.hi.y,x.hi.z,x.hi.w,x.last};
        unsigned c[8];
#pragma unroll
        for(unsigned k=0;k<8U;++k)c[k]=__builtin_amdgcn_perm(q[k+1U],q[k],select);
        b0=wmma_v4i{static_cast<int>(c[0]),static_cast<int>(c[1]),static_cast<int>(c[2]),static_cast<int>(c[3])};
        b1=wmma_v4i{static_cast<int>(c[4]),static_cast<int>(c[5]),static_cast<int>(c[6]),static_cast<int>(c[7])};
        d=scale_f32(static_cast<unsigned short>((q[0]>>(odd?16U:0U))&65535U));
        m=0.0F;
    }
}
// Down chains of one wave for width = max_rows: groups ascending in phases of four (group
// 4k + j adds to chain j), two phase buffers in turn: the next phase loads while one computes.
template<bool Q51,unsigned V,unsigned Width=max_rows>
__device__ __forceinline__ void down_chains(const unsigned char* row_weights,const WmmaRowsStage<Width/32U>& s,unsigned i,unsigned h,
    float (&out)[8]) {
    static_assert(Width > 0U && Width % 128U == 0U);
    constexpr unsigned Phases=Width/128U;
    struct Phase { DownBlock<Q51> block[4]; };
    const auto load=[&](unsigned phase,Phase& x) {
#pragma unroll
        for(unsigned j=0;j<4U;++j)x.block[j]=down_block<Q51>(row_weights,4U*phase+j);
    };
    Chains<V> chains;
    const auto step=[&](unsigned phase,const Phase& cur) {
#pragma unroll
        for(unsigned j=0;j<4U;++j) {
            const unsigned group=4U*phase+j;
            wmma_v4i b0,b1;float d,m;
            down_operands<Q51>(cur.block[j],j,b0,b1,d,m);
            const wmma_v8i r=group_dot(s.a[2U*group][i],b0,s.a[2U*group+1U][i],b1);
            float deltas[8],sums[8];
            row_values<V>(&s.delta[group][8U*h],deltas);
            if constexpr(Q51)row_values<V>(&s.sum[group][8U*h],sums);
#pragma unroll
            for(unsigned e=0;e<V;++e) {
                const float first_term=d*group_float(r[e]);
                float combined=first_term;
                if constexpr(Q51) {
                    const float correction=m*sums[e];
                    combined=first_term+correction;
                }
                const float contribution=deltas[e]*combined;
                chains.acc[j][e]=chains.acc[j][e]+contribution;
            }
        }
    };
    Phase x[2];
    load(0U,x[0]);
    // With an even phase count `phase+1 < Phases` is provable, the guard folds away and the scheduler overlaps
    // a third phase buffer (Width 512: 227/240 VGPRs against 161/187, and the CI toolchain spills). An opaque
    // count keeps the guards as block boundaries, as odd counts already have them; loads, WMMAs and the
    // accumulation order are unchanged, so the bits are too. Odd counts keep their code.
    unsigned phases=Phases;
    if constexpr(Phases%2U==0U) asm volatile("" : "+s"(phases));
#pragma unroll 1
    for(unsigned phase=0;phase<phases;phase+=2U) {
        if(phase+1U<phases)load(phase+1U,x[1]);
        step(phase,x[0]);
        if(phase+1U<phases) {
            if(phase+2U<phases)load(phase+2U,x[0]);
            step(phase+1U,x[1]);
        }
    }
    chains.fold(out);
}
// Down of one CSR batch (<= 16 assignments) for Waves 16-row tiles of the hidden output, width =
// max_rows. Grid x = batch, y = row tile.
template<bool Q51,unsigned Waves,bool Q4K=false,bool Round=false,bool Compact=false,
         class View=PrefillRows,unsigned Width=max_rows>
__global__ __launch_bounds__(32U*Waves) void down_prefill_wmma(const unsigned char* weights,View view,unsigned hidden,unsigned width) {
    constexpr unsigned Outs=16U*Waves,Groups=(Q4K?c1_max_rows:Width)/32U;
    const auto& csr=view.csr;
    if(const auto failure=wmma_a8_status(view)) {
        if constexpr(requires { view.window_rows; })
            if(blockIdx.x==0U&&blockIdx.y==0U&&threadIdx.x==0U) csr.summary[0]=failure;
        return;
    }
    if(blockIdx.x>=csr.summary[2])return;
    unsigned begin=csr.begins[blockIdx.x],count=csr.begins[blockIdx.x+1U]-begin;
    const unsigned expert=csr.experts[blockIdx.x];
    if constexpr(Q4K) {
        const unsigned first=blockIdx.z*wmma_batch;
        if(first>=count)return;
        begin+=first;
        count=min(count-first,wmma_batch);
    }
    __shared__ WmmaRowsStage<Groups> s;
    __shared__ unsigned row_of[wmma_batch],slot_of[wmma_batch];
    if(threadIdx.x<wmma_batch&&threadIdx.x<count){row_of[threadIdx.x]=csr.rows[begin+threadIdx.x];slot_of[threadIdx.x]=csr.slots[begin+threadIdx.x];}
    __syncthreads();
    const unsigned groups=width/32U;
    wmma_stage_rows<Groups>(s,count,width,32U*Waves,[&](unsigned a){return at(view.down_codes,row_of[a])+slot_of[a]*width;},
        [&](unsigned a){return at(view.down_deltas,row_of[a])+slot_of[a]*groups;},
        [&](unsigned a){return at(view.down_sums,row_of[a])+slot_of[a]*groups;});
    __syncthreads();
    const unsigned lane=threadIdx.x&31U,wave=threadIdx.x/32U,i=lane&15U,h=lane>>4U,valid=(count+1U)/2U;
    constexpr unsigned block_bytes=Q51?24U:34U;
    const unsigned row=blockIdx.y*Outs+16U*wave+i;
    const unsigned stride=Q4K?width/256U*144U:groups*block_bytes;
    const auto* row_weights=weights+(static_cast<unsigned long long>(expert)*hidden+row)*stride;
    float result[8]={};
    const auto compute=[&]<unsigned V>() {
        if constexpr(Q4K)gate_up_chains<false,V>(row_weights,s,width/256U,i,h,result);
        else down_chains<Q51,V,Width>(row_weights,s,i,h,result);
    };
    if(valid<=2U)compute.template operator()<2U>();
    else if(valid<=4U)compute.template operator()<4U>();
    else compute.template operator()<8U>();
#pragma unroll
    for(unsigned e=0;e<8U;++e)if(2U*e+h<count) {
        const unsigned a=2U*e+h;
        auto* const raw=at(view.rawdots,row_of[a]);
        const unsigned index=slot_of[a]*hidden+row;
        if constexpr(Compact)
            ::strix::moe_route_bf16_store(reinterpret_cast<std::uint16_t*>(raw),index,result[e]);
        else raw[index]=Round?strix::ops::glu::epilogue<strix::ops::glu::Round::bf16>(result[e],nullptr,row):result[e];
    }
}

// Native 68B/group symmetric INT4 g128 iu8 WMMA chains (int4_g128_numerical_identity / int4_g128_a8_down_numerical_identity):
// Bit-identical to project_int4_g128 and down_rawdots_int4_g128!
// Per 128-weight group g = 0..groups128-1:
//   t_sub = delta_{4g+sub} * (group_float(r_sub) - 8.0F * sum_{4g+sub}),
//   term  = scale_g * ((t_0 + t_1) + (t_2 + t_3)),
//   acc[g & 1U] = acc[g & 1U] + term; fold: acc[0] + acc[1].
template<unsigned V, unsigned Groups>
__device__ __forceinline__ void int4_g128_chains(const unsigned char* w, const WmmaRowsStage<Groups>& s,
    unsigned groups128, unsigned i, unsigned h, float (&out)[8]) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    struct Block {
        float scale;
        unsigned words[16];
    };
    const auto load = [&](unsigned g, Block& x) {
        const auto* packed = w + g * g128::kBlockBytes;
        __builtin_memcpy(&x.scale, packed, sizeof(x.scale));
        __builtin_memcpy(x.words, packed + 4U, sizeof(x.words));
    };
    float acc[2][8];
#pragma unroll
    for (unsigned p = 0; p < 2U; ++p)
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) acc[p][e] = 0.0F;
    const auto eval_sub = [&](const Block& cur, unsigned g, unsigned sub, float (&t_out)[8]) {
        unsigned q0, q1, q2, q3, q4, q5, q6, q7;
        g128::unpack_word_u8x4(cur.words[sub * 4U + 0U], q0, q1);
        g128::unpack_word_u8x4(cur.words[sub * 4U + 1U], q2, q3);
        g128::unpack_word_u8x4(cur.words[sub * 4U + 2U], q4, q5);
        g128::unpack_word_u8x4(cur.words[sub * 4U + 3U], q6, q7);
        const wmma_v4i b0{static_cast<int>(q0), static_cast<int>(q1), static_cast<int>(q2), static_cast<int>(q3)};
        const wmma_v4i b1{static_cast<int>(q4), static_cast<int>(q5), static_cast<int>(q6), static_cast<int>(q7)};
        const unsigned g32 = 4U * g + sub;
        const wmma_v8i r = group_dot(s.a[2U * g32][i], b0, s.a[2U * g32 + 1U][i], b1);
        float deltas[8], sums[8];
        row_values<V>(&s.delta[g32][8U * h], deltas);
        row_values<V>(&s.sum[g32][8U * h], sums);
#pragma unroll
        for (unsigned e = 0; e < V; ++e) {
            const float diff = group_float(r[e]) - 8.0F * sums[e];
            t_out[e] = deltas[e] * diff;
        }
    };
    const auto step = [&](unsigned g, const Block& cur) {
        float t_even[8], t_odd[8], s01[8];
        eval_sub(cur, g, 0U, t_even);
        eval_sub(cur, g, 1U, t_odd);
#pragma unroll
        for (unsigned e = 0; e < V; ++e) s01[e] = t_even[e] + t_odd[e];
        eval_sub(cur, g, 2U, t_even);
        eval_sub(cur, g, 3U, t_odd);
        const unsigned slot = g & 1U;
#pragma unroll
        for (unsigned e = 0; e < V; ++e) {
            const float s23 = t_even[e] + t_odd[e];
            const float sum4 = s01[e] + s23;
            const float term = cur.scale * sum4;
            acc[slot][e] = acc[slot][e] + term;
        }
    };
    Block x[2];
    load(0U, x[0]);
#pragma unroll 1
    for (unsigned g = 0; g < groups128; g += 2U) {
        if (g + 1U < groups128) load(g + 1U, x[1]);
        step(g, x[0]);
        if (g + 1U < groups128) {
            if (g + 2U < groups128) load(g + 2U, x[0]);
            step(g + 1U, x[1]);
        }
    }
#pragma unroll
    for (unsigned e = 0; e < V; ++e) out[e] = acc[0][e] + acc[1][e];
}

// Grouped-prefill iu8 WMMA gate/up + clamped SwiGLU + A8 down quantizer for native int4_g128 experts.
// Grid x = CSR batch (count <= 16), y = output tile (8 * Waves outputs per CTA).
template<unsigned Waves>
__global__ __launch_bounds__(32U * Waves) void project_prefill_wmma_int4_g128(
    const unsigned char* gate, const unsigned char* up, PrefillRows view,
    unsigned hidden, unsigned outputs, float swiglu_limit) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    constexpr unsigned Outs = 8U * Waves, Groups = max_hidden / 32U;
    const auto& csr = view.csr;
    if ((wmma_a8_status(view) & ~projection_nonfinite) || blockIdx.x >= csr.summary[2]) return;
    const unsigned begin = csr.begins[blockIdx.x], count = csr.begins[blockIdx.x + 1U] - begin;
    const unsigned expert = csr.experts[blockIdx.x];
    __shared__ union { WmmaRowsStage<Groups> s; float tile[2][wmma_batch][Outs]; } lds;
    __shared__ unsigned row_of[wmma_batch], slot_of[wmma_batch];
    if (threadIdx.x < wmma_batch && threadIdx.x < count) {
        row_of[threadIdx.x] = csr.rows[begin + threadIdx.x];
        slot_of[threadIdx.x] = csr.slots[begin + threadIdx.x];
    }
    __syncthreads();
    wmma_stage_rows<Groups>(lds.s, count, hidden, 32U * Waves,
        [&](unsigned a) { return at(view.codes, row_of[a]); },
        [&](unsigned a) { return at(view.deltas, row_of[a]); },
        [&](unsigned a) { return at(view.sums, row_of[a]); });
    __syncthreads();
    const unsigned lane = threadIdx.x & 31U, wave = threadIdx.x / 32U;
    const unsigned i = lane & 15U, h = lane >> 4U, m = wave & 1U, t = wave >> 1U;
    const unsigned tile_base = blockIdx.y * Outs, out = tile_base + 16U * t + i;
    const unsigned groups128 = hidden / g128::kGroupSize, valid = (count + 1U) / 2U;
    const auto* w = (m == 0U ? gate : up) +
                    (static_cast<unsigned long long>(expert) * outputs + out) * groups128 * g128::kBlockBytes;
    float result[8] = {};
    if (valid <= 2U) int4_g128_chains<2U>(w, lds.s, groups128, i, h, result);
    else if (valid <= 4U) int4_g128_chains<4U>(w, lds.s, groups128, i, h, result);
    else int4_g128_chains<8U>(w, lds.s, groups128, i, h, result);
    __syncthreads();
#pragma unroll
    for (unsigned e = 0; e < 8U; ++e) if (2U * e + h < count) lds.tile[m][2U * e + h][16U * t + i] = result[e];
    __syncthreads();
    constexpr unsigned Quads = Outs / 32U;
    const bool write_output = view.output.base != nullptr;
    for (unsigned job = wave; job < count * Quads; job += Waves) {
        const unsigned a = job / Quads, quad = job % Quads, tile_index = tile_base / 32U + quad;
        const auto r = row_of[a], slot = slot_of[a];
        float* output = write_output ? at(view.output, r) : nullptr;
        const unsigned feature = tile_index * 32U + lane, at_slot = slot * 2U * outputs + feature;
        const float g = lds.tile[0][a][32U * quad + lane], u = lds.tile[1][a][32U * quad + lane];
        const auto clamped = strix::moe::swiglu_clamp(g, u, swiglu_limit);
        const float hv = (clamped.gate / (1.0F + expf(-clamped.gate))) * clamped.up;
        if (write_output) output[at_slot + outputs] = u;
        const unsigned bad = static_cast<unsigned>(__ballot(!isfinite(g) || !isfinite(u) || !isfinite(hv)));
        if (bad != 0U) {
            if (write_output) output[at_slot] = g;
            if (lane == 0U) {
                atomicOr(at(view.status, r), projection_nonfinite);
                atomicOr(csr.summary, projection_nonfinite);
            }
            continue;
        }
        float x = fabsf(hv);
        for (int stride = 16; stride != 0; stride /= 2) x = fmaxf(x, strix::hip_wave32_dpp::xor32(x, stride));
        const bool tiny = x > 0.0F && x < 0x1p-119F;
        const float delta = x == 0.0F || tiny ? 1.0F : divide_rne(x, 127.0F);
        const float rounded = tiny ? 0.0F : rintf(divide_rne(hv, delta));
        const int code = static_cast<int>(fminf(127.0F, fmaxf(-127.0F, rounded)));
        int sum = code;
        for (int stride = 16; stride != 0; stride /= 2) sum += strix::hip_wave32_dpp::xor32(sum, stride);
        if (write_output) output[at_slot] = hv;
        at(view.down_codes, r)[slot * outputs + feature] = static_cast<signed char>(code);
        if (lane == 0U) {
            at(view.down_deltas, r)[slot * (outputs / 32U) + tile_index] = delta;
            at(view.down_sums, r)[slot * (outputs / 32U) + tile_index] = sum;
        }
    }
}

// Grouped-prefill iu8 WMMA down projection for native int4_g128 experts.
// Grid x = CSR batch (count <= 16), y = hidden output tile (16 * Waves outputs per CTA).
template<unsigned Waves, bool Round = false, bool Compact = false>
__global__ __launch_bounds__(32U * Waves) void down_prefill_wmma_int4_g128(
    const unsigned char* weights, PrefillRows view, unsigned hidden, unsigned width) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    constexpr unsigned Outs = 16U * Waves, Groups = c1_max_rows / 32U;
    const auto& csr = view.csr;
    if (wmma_a8_status(view) || blockIdx.x >= csr.summary[2]) return;
    const unsigned begin = csr.begins[blockIdx.x], count = csr.begins[blockIdx.x + 1U] - begin;
    const unsigned expert = csr.experts[blockIdx.x];
    __shared__ WmmaRowsStage<Groups> s;
    __shared__ unsigned row_of[wmma_batch], slot_of[wmma_batch];
    if (threadIdx.x < wmma_batch && threadIdx.x < count) {
        row_of[threadIdx.x] = csr.rows[begin + threadIdx.x];
        slot_of[threadIdx.x] = csr.slots[begin + threadIdx.x];
    }
    __syncthreads();
    const unsigned groups = width / 32U;
    wmma_stage_rows<Groups>(s, count, width, 32U * Waves,
        [&](unsigned a) { return at(view.down_codes, row_of[a]) + slot_of[a] * width; },
        [&](unsigned a) { return at(view.down_deltas, row_of[a]) + slot_of[a] * groups; },
        [&](unsigned a) { return at(view.down_sums, row_of[a]) + slot_of[a] * groups; });
    __syncthreads();
    const unsigned lane = threadIdx.x & 31U, wave = threadIdx.x / 32U;
    const unsigned i = lane & 15U, h = lane >> 4U, valid = (count + 1U) / 2U;
    const unsigned row = blockIdx.y * Outs + 16U * wave + i;
    const unsigned groups128 = width / g128::kGroupSize;
    const auto* row_weights = weights + (static_cast<unsigned long long>(expert) * hidden + row) * groups128 * g128::kBlockBytes;
    float result[8] = {};
    if (valid <= 2U) int4_g128_chains<2U>(row_weights, s, groups128, i, h, result);
    else if (valid <= 4U) int4_g128_chains<4U>(row_weights, s, groups128, i, h, result);
    else int4_g128_chains<8U>(row_weights, s, groups128, i, h, result);
#pragma unroll
    for (unsigned e = 0; e < 8U; ++e) if (2U * e + h < count) {
        const unsigned a = 2U * e + h;
        auto* const raw = at(view.rawdots, row_of[a]);
        const unsigned index = slot_of[a] * hidden + row;
        if constexpr (Compact)
            ::strix::moe_route_bf16_store(reinterpret_cast<std::uint16_t*>(raw), index, result[e]);
        else
            raw[index] = Round ? strix::ops::glu::epilogue<strix::ops::glu::Round::bf16>(result[e], nullptr, row) : result[e];
    }
}

// Loop-16 wide-batch (count <= 64) iu8 WMMA kernels for native int4_g128 experts.
// Keeps the exact zero-barrier, double-buffered int4_g128_chains inner loop while stepping through
// up to 64 assignments of the same expert inside one CTA (keeping the expert's 104 KiB weight slice
// hot in L1/L2 across sub-batches and specializing Groups=48 for hidden<=1536 to cut project LDS 51->30 KiB).
template<unsigned Waves, unsigned Groups = max_hidden / 32U>
__global__ __launch_bounds__(32U * Waves) void project_prefill_wmma_int4_g128_loop16(
    const unsigned char* gate, const unsigned char* up, PrefillRows view,
    unsigned hidden, unsigned outputs, float swiglu_limit) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    constexpr unsigned Outs = 8U * Waves;
    const auto& csr = view.csr;
    if ((wmma_a8_status(view) & ~projection_nonfinite) || blockIdx.x >= csr.summary[2]) return;
    const unsigned batch_begin = csr.begins[blockIdx.x], total = csr.begins[blockIdx.x + 1U] - batch_begin;
    const unsigned expert = csr.experts[blockIdx.x];
    __shared__ union { WmmaRowsStage<Groups> s; float tile[2][wmma_batch][Outs]; } lds;
    __shared__ unsigned row_of[wmma_batch], slot_of[wmma_batch];
    const unsigned lane = threadIdx.x & 31U, wave = threadIdx.x / 32U;
    const unsigned i = lane & 15U, h = lane >> 4U, m = wave & 1U, t = wave >> 1U;
    const unsigned tile_base = blockIdx.y * Outs, out = tile_base + 16U * t + i;
    const unsigned groups128 = hidden / g128::kGroupSize;
    const auto* w = (m == 0U ? gate : up) +
                    (static_cast<unsigned long long>(expert) * outputs + out) * groups128 * g128::kBlockBytes;
    constexpr unsigned Quads = Outs / 32U;
    const bool write_output = view.output.base != nullptr;
#pragma unroll 1
    for (unsigned first = 0; first < total; first += wmma_batch) {
        if (first != 0U) __syncthreads();
        const unsigned count = min(total - first, wmma_batch);
        if (threadIdx.x < count) {
            row_of[threadIdx.x] = csr.rows[batch_begin + first + threadIdx.x];
            slot_of[threadIdx.x] = csr.slots[batch_begin + first + threadIdx.x];
        }
        __syncthreads();
        wmma_stage_rows<Groups>(lds.s, count, hidden, 32U * Waves,
            [&](unsigned a) { return at(view.codes, row_of[a]); },
            [&](unsigned a) { return at(view.deltas, row_of[a]); },
            [&](unsigned a) { return at(view.sums, row_of[a]); });
        __syncthreads();
        const unsigned valid = (count + 1U) / 2U;
        float result[8] = {};
        if (valid <= 2U) int4_g128_chains<2U>(w, lds.s, groups128, i, h, result);
        else if (valid <= 4U) int4_g128_chains<4U>(w, lds.s, groups128, i, h, result);
        else int4_g128_chains<8U>(w, lds.s, groups128, i, h, result);
        __syncthreads();
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) if (2U * e + h < count) lds.tile[m][2U * e + h][16U * t + i] = result[e];
        __syncthreads();
        for (unsigned job = wave; job < count * Quads; job += Waves) {
            const unsigned a = job / Quads, quad = job % Quads, tile_index = tile_base / 32U + quad;
            const auto r = row_of[a], slot = slot_of[a];
            float* output = write_output ? at(view.output, r) : nullptr;
            const unsigned feature = tile_index * 32U + lane, at_slot = slot * 2U * outputs + feature;
            const float g = lds.tile[0][a][32U * quad + lane], u = lds.tile[1][a][32U * quad + lane];
            const auto clamped = strix::moe::swiglu_clamp(g, u, swiglu_limit);
            const float hv = (clamped.gate / (1.0F + expf(-clamped.gate))) * clamped.up;
            if (write_output) output[at_slot + outputs] = u;
            const unsigned bad = static_cast<unsigned>(__ballot(!isfinite(g) || !isfinite(u) || !isfinite(hv)));
            if (bad != 0U) {
                if (write_output) output[at_slot] = g;
                if (lane == 0U) {
                    atomicOr(at(view.status, r), projection_nonfinite);
                    atomicOr(csr.summary, projection_nonfinite);
                }
                continue;
            }
            float x = fabsf(hv);
            for (int stride = 16; stride != 0; stride /= 2) x = fmaxf(x, strix::hip_wave32_dpp::xor32(x, stride));
            const bool tiny = x > 0.0F && x < 0x1p-119F;
            const float delta = x == 0.0F || tiny ? 1.0F : divide_rne(x, 127.0F);
            const float rounded = tiny ? 0.0F : rintf(divide_rne(hv, delta));
            const int code = static_cast<int>(fminf(127.0F, fmaxf(-127.0F, rounded)));
            int sum = code;
            for (int stride = 16; stride != 0; stride /= 2) sum += strix::hip_wave32_dpp::xor32(sum, stride);
            if (write_output) output[at_slot] = hv;
            at(view.down_codes, r)[slot * outputs + feature] = static_cast<signed char>(code);
            if (lane == 0U) {
                at(view.down_deltas, r)[slot * (outputs / 32U) + tile_index] = delta;
                at(view.down_sums, r)[slot * (outputs / 32U) + tile_index] = sum;
            }
        }
    }
}

template<unsigned Waves, bool Round = false, bool Compact = false>
__global__ __launch_bounds__(32U * Waves) void down_prefill_wmma_int4_g128_loop16(
    const unsigned char* weights, PrefillRows view, unsigned hidden, unsigned width) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    constexpr unsigned Outs = 16U * Waves, Groups = c1_max_rows / 32U;
    const auto& csr = view.csr;
    if (wmma_a8_status(view) || blockIdx.x >= csr.summary[2]) return;
    const unsigned batch_begin = csr.begins[blockIdx.x], total = csr.begins[blockIdx.x + 1U] - batch_begin;
    const unsigned expert = csr.experts[blockIdx.x];
    __shared__ WmmaRowsStage<Groups> s;
    __shared__ unsigned row_of[wmma_batch], slot_of[wmma_batch];
    const unsigned groups = width / 32U;
    const unsigned lane = threadIdx.x & 31U, wave = threadIdx.x / 32U;
    const unsigned i = lane & 15U, h = lane >> 4U;
    const unsigned row = blockIdx.y * Outs + 16U * wave + i;
    const unsigned groups128 = width / g128::kGroupSize;
    const auto* row_weights = weights + (static_cast<unsigned long long>(expert) * hidden + row) * groups128 * g128::kBlockBytes;
#pragma unroll 1
    for (unsigned first = 0; first < total; first += wmma_batch) {
        if (first != 0U) __syncthreads();
        const unsigned count = min(total - first, wmma_batch);
        if (threadIdx.x < count) {
            row_of[threadIdx.x] = csr.rows[batch_begin + first + threadIdx.x];
            slot_of[threadIdx.x] = csr.slots[batch_begin + first + threadIdx.x];
        }
        __syncthreads();
        wmma_stage_rows<Groups>(s, count, width, 32U * Waves,
            [&](unsigned a) { return at(view.down_codes, row_of[a]) + slot_of[a] * width; },
            [&](unsigned a) { return at(view.down_deltas, row_of[a]) + slot_of[a] * groups; },
            [&](unsigned a) { return at(view.down_sums, row_of[a]) + slot_of[a] * groups; });
        __syncthreads();
        const unsigned valid = (count + 1U) / 2U;
        float result[8] = {};
        if (valid <= 2U) int4_g128_chains<2U>(row_weights, s, groups128, i, h, result);
        else if (valid <= 4U) int4_g128_chains<4U>(row_weights, s, groups128, i, h, result);
        else int4_g128_chains<8U>(row_weights, s, groups128, i, h, result);
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) if (2U * e + h < count) {
            const unsigned a = 2U * e + h;
            auto* const raw = at(view.rawdots, row_of[a]);
            const unsigned index = slot_of[a] * hidden + row;
            if constexpr (Compact)
                ::strix::moe_route_bf16_store(reinterpret_cast<std::uint16_t*>(raw), index, result[e]);
            else
                raw[index] = Round ? strix::ops::glu::epilogue<strix::ops::glu::Round::bf16>(result[e], nullptr, row) : result[e];
        }
    }
}

// Zero-barrier 32-row stage (for hidden/width <= 1536 -> Groups = 48 -> 60.0 KiB LDS <= 64 KiB).
// Stages all 12 int4_g128 groups for up to 32 rows at once with ZERO K-loop __syncthreads(),
// loading and unpacking each 68-byte weight block once per 32 rows (SubPerWave = 2) or sharing
// L0 across MWaves = 2 lockstep waves (SubPerWave = 1). Exact 0-ULP match to int4_g128_chains.
template<unsigned Groups>
struct WmmaRowsStage32 {
    wmma_v4i a[2U * Groups][2U][wmma_batch];
    float delta[Groups][2U][wmma_batch];
    int sum8[Groups][2U][wmma_batch];  // 8 * int_sum, subtracted directly from wmma_magic-biased int32 dot
};

template<unsigned Groups, class Codes, class Deltas, class Sums>
__device__ __forceinline__ void wmma_stage_rows32(
    WmmaRowsStage32<Groups>& s, unsigned count, unsigned sub_batches, unsigned width, unsigned threads,
    const Codes& codes, const Deltas& deltas, const Sums& sums) {
    const unsigned staged_rows = sub_batches * wmma_batch;
    const unsigned planes = width / 16U, groups = width / 32U;
    for (unsigned item = threadIdx.x; item < staged_rows * planes; item += threads) {
        const unsigned row_idx = item / planes, k = item % planes;
        const unsigned sb = row_idx / wmma_batch, a = row_idx % wmma_batch;
        wmma_v4i v{0, 0, 0, 0};
        if (row_idx < count) v = *reinterpret_cast<const wmma_v4i*>(codes(row_idx) + 16U * k);
        s.a[k][sb][a] = v;
    }
    for (unsigned item = threadIdx.x; item < staged_rows * groups; item += threads) {
        const unsigned row_idx = item / groups, g = item % groups;
        const unsigned sb = row_idx / wmma_batch, a = row_idx % wmma_batch;
        const unsigned slot = wmma_row_slot(a);
        float e = 0.0F;
        int f8 = 0;
        if (row_idx < count) {
            e = deltas(row_idx)[g];
            f8 = sums(row_idx)[g] * 8;
        }
        s.delta[g][sb][slot] = e;
        s.sum8[g][sb][slot] = f8;
    }
}

template<unsigned V>
__device__ __forceinline__ void row_values_i32(const int* p, int (&x)[8]) {
    const int4 lo = reinterpret_cast<const int4*>(p)[0];
    x[0] = lo.x; x[1] = lo.y;
    if constexpr (V > 2U) { x[2] = lo.z; x[3] = lo.w; }
    if constexpr (V > 4U) {
        const int4 hi = reinterpret_cast<const int4*>(p)[1];
        x[4] = hi.x; x[5] = hi.y; x[6] = hi.z; x[7] = hi.w;
    }
}

// Double-buffered 32-row (2 x 16-row WMMA sub-batch) chains for int4_g128.
// Keeping the runtime `sub_batches` guard inside `eval_sub`/`step` preserves basic-block boundaries between
// sub-batches so the AMDGPU scheduler stays under ~200 VGPRs with zero scratch spills (vs >256 VGPRs if fused).
template<unsigned Groups>
__device__ __forceinline__ void int4_g128_chains_s32(
    const unsigned char* w, const WmmaRowsStage32<Groups>& s, unsigned sub_batches,
    unsigned groups128, unsigned i, unsigned h, float (&out)[2][8]) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    struct Block {
        float scale;
        unsigned words[16];
    };
    const auto load = [&](unsigned g, Block& x) {
        const auto* packed = w + g * g128::kBlockBytes;
        __builtin_memcpy(&x.scale, packed, sizeof(x.scale));
        __builtin_memcpy(x.words, packed + 4U, sizeof(x.words));
    };
    float acc[2][2][8];
#pragma unroll
    for (unsigned p = 0; p < 2U; ++p)
#pragma unroll
        for (unsigned sb = 0; sb < 2U; ++sb)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) acc[p][sb][e] = 0.0F;
    const auto step = [&]<unsigned Slot>(unsigned g, const Block& cur) {
        const auto eval_sub = [&](unsigned sub, float (&t_out)[2][8]) {
            unsigned q0, q1, q2, q3, q4, q5, q6, q7;
            g128::unpack_word_u8x4(cur.words[sub * 4U + 0U], q0, q1);
            g128::unpack_word_u8x4(cur.words[sub * 4U + 1U], q2, q3);
            g128::unpack_word_u8x4(cur.words[sub * 4U + 2U], q4, q5);
            g128::unpack_word_u8x4(cur.words[sub * 4U + 3U], q6, q7);
            const wmma_v4i b0{static_cast<int>(q0), static_cast<int>(q1), static_cast<int>(q2), static_cast<int>(q3)};
            const wmma_v4i b1{static_cast<int>(q4), static_cast<int>(q5), static_cast<int>(q6), static_cast<int>(q7)};
            const unsigned g32 = 4U * g + sub;
#pragma unroll
            for (unsigned sb = 0; sb < 2U; ++sb) {
                if (sb >= sub_batches) break;
                const wmma_v8i r = group_dot(s.a[2U * g32][sb][i], b0, s.a[2U * g32 + 1U][sb][i], b1);
                float deltas[8];
                int sum8s[8];
                row_values<8U>(&s.delta[g32][sb][8U * h], deltas);
                row_values_i32<8U>(&s.sum8[g32][sb][8U * h], sum8s);
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e) {
                    const float diff = group_float(r[e] - sum8s[e]);
                    t_out[sb][e] = deltas[e] * diff;
                }
            }
        };
        float t_even[2][8], t_odd[2][8], s01[2][8];
        eval_sub(0U, t_even);
        eval_sub(1U, t_odd);
#pragma unroll
        for (unsigned sb = 0; sb < 2U; ++sb)
            if (sb < sub_batches)
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e) s01[sb][e] = t_even[sb][e] + t_odd[sb][e];
        eval_sub(2U, t_even);
        eval_sub(3U, t_odd);
#pragma unroll
        for (unsigned sb = 0; sb < 2U; ++sb)
            if (sb < sub_batches)
#pragma unroll
                for (unsigned e = 0; e < 8U; ++e) {
                    const float s23 = t_even[sb][e] + t_odd[sb][e];
                    const float sum4 = s01[sb][e] + s23;
                    const float term = cur.scale * sum4;
                    acc[Slot][sb][e] = acc[Slot][sb][e] + term;
                }
    };
    Block x[2];
    load(0U, x[0]);
#pragma unroll 1
    for (unsigned g = 0; g < groups128; g += 2U) {
        if (g + 1U < groups128) load(g + 1U, x[1]);
        step.template operator()<0U>(g, x[0]);
        if (g + 1U < groups128) {
            if (g + 2U < groups128) load(g + 2U, x[0]);
            step.template operator()<1U>(g + 1U, x[1]);
        }
    }
#pragma unroll
    for (unsigned sb = 0; sb < 2U; ++sb)
#pragma unroll
        for (unsigned e = 0; e < 8U; ++e) out[sb][e] = acc[0][sb][e] + acc[1][sb][e];
}

template<unsigned Waves>
__global__ __launch_bounds__(32U * Waves) void project_prefill_wmma_int4_g128_stage32(
    const unsigned char* gate, const unsigned char* up, PrefillRows view,
    unsigned hidden, unsigned outputs, float swiglu_limit) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    constexpr unsigned Outs = 8U * Waves;
    constexpr unsigned Groups = c1_max_rows / 32U;
    const auto& csr = view.csr;
    // Grid x = output tile, y = CSR batch: keeps all output tiles of one batch (and adjacent batches of the same expert)
    // resident together in L2/MALL.
    const unsigned bx = blockIdx.y, by = blockIdx.x;
    if ((wmma_a8_status(view) & ~projection_nonfinite) || bx >= csr.summary[2]) return;
    const unsigned batch_begin = csr.begins[bx], total = csr.begins[bx + 1U] - batch_begin;
    const unsigned expert = csr.experts[bx];
    __shared__ union {
        WmmaRowsStage32<Groups> s;
        float tile[2][2U * wmma_batch][Outs];
    } lds;
    __shared__ unsigned row_of[2U * wmma_batch], slot_of[2U * wmma_batch];
    const unsigned lane = threadIdx.x & 31U, wave = threadIdx.x / 32U;
    const unsigned i = lane & 15U, h = lane >> 4U;
    const unsigned m = wave & 1U, t = wave >> 1U;
    const unsigned tile_base = by * Outs, out = tile_base + 16U * t + i;
    const unsigned groups128 = hidden / g128::kGroupSize;
    const auto* w = (m == 0U ? gate : up) +
                    (static_cast<unsigned long long>(expert) * outputs + out) * groups128 * g128::kBlockBytes;
    constexpr unsigned Quads = Outs / 32U;
    const bool write_output = view.output.base != nullptr;
#pragma unroll 1
    for (unsigned first = 0; first < total; first += 2U * wmma_batch) {
        if (first != 0U) __syncthreads();
        const unsigned count = min(total - first, 2U * wmma_batch);
        const unsigned sub_batches = (count + wmma_batch - 1U) / wmma_batch;
        if (threadIdx.x < count) {
            row_of[threadIdx.x] = csr.rows[batch_begin + first + threadIdx.x];
            slot_of[threadIdx.x] = csr.slots[batch_begin + first + threadIdx.x];
        }
        __syncthreads();
        wmma_stage_rows32<Groups>(lds.s, count, sub_batches, hidden, 32U * Waves,
            [&](unsigned a) { return at(view.codes, row_of[a]); },
            [&](unsigned a) { return at(view.deltas, row_of[a]); },
            [&](unsigned a) { return at(view.sums, row_of[a]); });
        __syncthreads();
        float res[2][8] = {};
        int4_g128_chains_s32<Groups>(w, lds.s, sub_batches, groups128, i, h, res);
        __syncthreads();
#pragma unroll
        for (unsigned sb = 0; sb < 2U; ++sb)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e)
                if (sb * wmma_batch + 2U * e + h < count)
                    lds.tile[m][sb * wmma_batch + 2U * e + h][16U * t + i] = res[sb][e];
        __syncthreads();
        for (unsigned job = wave; job < count * Quads; job += Waves) {
            const unsigned a = job / Quads, quad = job % Quads, tile_index = tile_base / 32U + quad;
            const auto r = row_of[a], slot = slot_of[a];
            float* output = write_output ? at(view.output, r) : nullptr;
            const unsigned feature = tile_index * 32U + lane, at_slot = slot * 2U * outputs + feature;
            const float g = lds.tile[0][a][32U * quad + lane], u = lds.tile[1][a][32U * quad + lane];
            const auto clamped = strix::moe::swiglu_clamp(g, u, swiglu_limit);
            const float hv = (clamped.gate / (1.0F + expf(-clamped.gate))) * clamped.up;
            if (write_output) output[at_slot + outputs] = u;
            const unsigned bad = static_cast<unsigned>(__ballot(!isfinite(g) || !isfinite(u) || !isfinite(hv)));
            if (bad != 0U) {
                if (write_output) output[at_slot] = g;
                if (lane == 0U) {
                    atomicOr(at(view.status, r), projection_nonfinite);
                    atomicOr(csr.summary, projection_nonfinite);
                }
                continue;
            }
            float x = fabsf(hv);
            for (int stride = 16; stride != 0; stride /= 2) x = fmaxf(x, strix::hip_wave32_dpp::xor32(x, stride));
            const bool tiny = x > 0.0F && x < 0x1p-119F;
            const float delta = x == 0.0F || tiny ? 1.0F : divide_rne(x, 127.0F);
            const float rounded = tiny ? 0.0F : rintf(divide_rne(hv, delta));
            const int code = static_cast<int>(fminf(127.0F, fmaxf(-127.0F, rounded)));
            int sum = code;
            for (int stride = 16; stride != 0; stride /= 2) sum += strix::hip_wave32_dpp::xor32(sum, stride);
            if (write_output) output[at_slot] = hv;
            at(view.down_codes, r)[slot * outputs + feature] = static_cast<signed char>(code);
            if (lane == 0U) {
                at(view.down_deltas, r)[slot * (outputs / 32U) + tile_index] = delta;
                at(view.down_sums, r)[slot * (outputs / 32U) + tile_index] = sum;
            }
        }
    }
}

template<unsigned Waves, bool Round = false, bool Compact = false>
__global__ __launch_bounds__(32U * Waves) void down_prefill_wmma_int4_g128_stage32(
    const unsigned char* weights, PrefillRows view, unsigned hidden, unsigned width) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    constexpr unsigned Outs = 16U * Waves;
    constexpr unsigned Groups = c1_max_rows / 32U;
    const auto& csr = view.csr;
    const unsigned bx = blockIdx.y, by = blockIdx.x;
    if (wmma_a8_status(view) || bx >= csr.summary[2]) return;
    const unsigned batch_begin = csr.begins[bx], total = csr.begins[bx + 1U] - batch_begin;
    const unsigned expert = csr.experts[bx];
    __shared__ WmmaRowsStage32<Groups> s;
    __shared__ unsigned row_of[2U * wmma_batch], slot_of[2U * wmma_batch];
    const unsigned groups = width / 32U;
    const unsigned lane = threadIdx.x & 31U, wave = threadIdx.x / 32U;
    const unsigned i = lane & 15U, h = lane >> 4U;
    const unsigned row = by * Outs + 16U * wave + i;
    const unsigned groups128 = width / g128::kGroupSize;
    const auto* row_weights = weights + (static_cast<unsigned long long>(expert) * hidden + row) * groups128 * g128::kBlockBytes;
#pragma unroll 1
    for (unsigned first = 0; first < total; first += 2U * wmma_batch) {
        if (first != 0U) __syncthreads();
        const unsigned count = min(total - first, 2U * wmma_batch);
        const unsigned sub_batches = (count + wmma_batch - 1U) / wmma_batch;
        if (threadIdx.x < count) {
            row_of[threadIdx.x] = csr.rows[batch_begin + first + threadIdx.x];
            slot_of[threadIdx.x] = csr.slots[batch_begin + first + threadIdx.x];
        }
        __syncthreads();
        wmma_stage_rows32<Groups>(s, count, sub_batches, width, 32U * Waves,
            [&](unsigned a) { return at(view.down_codes, row_of[a]) + slot_of[a] * width; },
            [&](unsigned a) { return at(view.down_deltas, row_of[a]) + slot_of[a] * groups; },
            [&](unsigned a) { return at(view.down_sums, row_of[a]) + slot_of[a] * groups; });
        __syncthreads();
        float res[2][8] = {};
        int4_g128_chains_s32<Groups>(row_weights, s, sub_batches, groups128, i, h, res);
#pragma unroll
        for (unsigned sb = 0; sb < 2U; ++sb)
#pragma unroll
            for (unsigned e = 0; e < 8U; ++e) {
                const unsigned a = sb * wmma_batch + 2U * e + h;
                if (a < count) {
                    auto* const raw = at(view.rawdots, row_of[a]);
                    const unsigned index = slot_of[a] * hidden + row;
                    if constexpr (Compact)
                        ::strix::moe_route_bf16_store(reinterpret_cast<std::uint16_t*>(raw), index, res[sb][e]);
                    else
                        raw[index] = Round ? strix::ops::glu::epilogue<strix::ops::glu::Round::bf16>(res[sb][e], nullptr, row) : res[sb][e];
                }
            }
    }
}

// K-tiled 64-row stage (PhaseGroups = 24 -> 6 int4_g128 blocks = 768 elements/phase -> 60.0 KiB LDS <= 64 KiB).
// Stages up to 64 rows (4 x 16-row WMMA sub-batches) per K-phase so every 68-byte weight block is read
// strictly 1.0x from global memory across all 1..64 rows (1 mid-K __syncthreads() at K=1536), unpacking
// each weight block once across up to 4 WMMAs. Pre-folds `wmma_magic - 8 * sum` into the staged WMMA C
// accumulator (eliminating per-element v_sub_nc_u32 + wmma_magic v_mov) and pipelines half-block Dword4
// weight loads with interleaved (sub 0,1) and (sub 2,3) WMMA pairs under 192 VGPRs (2 CTAs/WGP, 0 scratch).
// Exact 0-ULP match to int4_g128_chains and stage32.
template<unsigned Groups>
struct WmmaRowsStage64 {
    wmma_v4i a[2U * Groups][4U][wmma_batch];
    float delta[Groups][4U][wmma_batch];
    int bias[Groups][4U][wmma_batch];  // wmma_magic - 8 * int_sum: fed directly as WMMA C accumulator (0-ULP!)
};

template<unsigned Groups, bool FullPhase, class Codes, class Deltas, class Sums>
__device__ __forceinline__ void wmma_stage_rows64_impl(
    WmmaRowsStage64<Groups>& s, unsigned count, unsigned sub_batches,
    unsigned phase_groups32, unsigned threads,
    const Codes& codes, const Deltas& deltas, const Sums& sums) {
    const unsigned staged_rows = sub_batches * wmma_batch;
    const unsigned groups = FullPhase ? Groups : phase_groups32;
    const unsigned planes = 2U * groups;
    for (unsigned item = threadIdx.x; item < staged_rows * planes; item += threads) {
        const unsigned row_idx = item / planes, k = item % planes;
        const unsigned sb = row_idx / wmma_batch, a = row_idx % wmma_batch;
        wmma_v4i v{0, 0, 0, 0};
        if (row_idx < count) v = *reinterpret_cast<const wmma_v4i*>(codes(row_idx) + 16U * k);
        s.a[k][sb][a] = v;
    }
    for (unsigned item = threadIdx.x; item < staged_rows * groups; item += threads) {
        const unsigned row_idx = item / groups, g = item % groups;
        const unsigned sb = row_idx / wmma_batch, a = row_idx % wmma_batch;
        const unsigned slot = wmma_row_slot(a);
        float e = 0.0F;
        int b = wmma_magic;
        if (row_idx < count) {
            e = deltas(row_idx)[g];
            b = wmma_magic - sums(row_idx)[g] * 8;
        }
        s.delta[g][sb][slot] = e;
        s.bias[g][sb][slot] = b;
    }
}

template<unsigned Groups, class Codes, class Deltas, class Sums>
__device__ __forceinline__ void wmma_stage_rows64(
    WmmaRowsStage64<Groups>& s, unsigned count, unsigned sub_batches,
    unsigned phase_groups32, unsigned threads,
    const Codes& codes, const Deltas& deltas, const Sums& sums) {
    if (phase_groups32 == Groups) {
        wmma_stage_rows64_impl<Groups, true>(s, count, sub_batches, Groups, threads, codes, deltas, sums);
    } else {
        wmma_stage_rows64_impl<Groups, false>(s, count, sub_batches, phase_groups32, threads, codes, deltas, sums);
    }
}

template<unsigned Groups>
__device__ __forceinline__ void int4_g128_chains_s64_phase(
    const unsigned char* w_row, unsigned g_base, unsigned phase_g128,
    const WmmaRowsStage64<Groups>& s, unsigned sub_batches, unsigned i, unsigned h,
    float (&acc)[2][4][8]) {
    namespace g128 = strix::moe_core::int4_g128_a8;

    const auto pin_f32x8 = [](float (&v)[8]) {
        __asm__ volatile(""
                         : "+v"(v[0]), "+v"(v[1]), "+v"(v[2]), "+v"(v[3]),
                           "+v"(v[4]), "+v"(v[5]), "+v"(v[6]), "+v"(v[7]));
    };

    // Interleaved pair of two consecutive 32-element sub-groups (subA, subB) for one 16-row sub-batch:
    // schedules da behind subA's 2x v_wmma, issues subB's bias/codes before subA's FP32 scale so they
    // hide behind subA's math, and issues db before subB's 2x v_wmma so db hides behind subB's 32 cycles.
    const auto eval_sub_pair_sum = [&](unsigned g32_a, const wmma_v4i& ba0, const wmma_v4i& ba1,
                                       const wmma_v4i& bb0, const wmma_v4i& bb1,
                                       unsigned sb, float (&sum_out)[8]) {
        const unsigned g32_b = g32_a + 1U;
        const int4 ba_lo = reinterpret_cast<const int4*>(&s.bias[g32_a][sb][8U * h])[0];
        const int4 ba_hi = reinterpret_cast<const int4*>(&s.bias[g32_a][sb][8U * h])[1];
        const wmma_v4i aa0 = s.a[2U * g32_a][sb][i];
        const wmma_v4i aa1 = s.a[2U * g32_a + 1U][sb][i];
        float da[8];
        row_values<8U>(&s.delta[g32_a][sb][8U * h], da);

        const wmma_v8i init_a{ba_lo.x, ba_lo.y, ba_lo.z, ba_lo.w, ba_hi.x, ba_hi.y, ba_hi.z, ba_hi.w};
        const wmma_v8i ca = STRIX_HIP_WMMA_IU8(true, aa0, true, ba0, init_a, false);
        const wmma_v8i ra = STRIX_HIP_WMMA_IU8(true, aa1, true, ba1, ca, false);

        const int4 bb_lo = reinterpret_cast<const int4*>(&s.bias[g32_b][sb][8U * h])[0];
        const int4 bb_hi = reinterpret_cast<const int4*>(&s.bias[g32_b][sb][8U * h])[1];
        const wmma_v4i ab0 = s.a[2U * g32_b][sb][i];
        const wmma_v4i ab1 = s.a[2U * g32_b + 1U][sb][i];

        float ta[8];
#pragma unroll
        for (unsigned e = 0U; e < 8U; ++e) ta[e] = da[e] * group_float(ra[e]);

        float db[8];
        row_values<8U>(&s.delta[g32_b][sb][8U * h], db);
        const wmma_v8i init_b{bb_lo.x, bb_lo.y, bb_lo.z, bb_lo.w, bb_hi.x, bb_hi.y, bb_hi.z, bb_hi.w};
        const wmma_v8i cb = STRIX_HIP_WMMA_IU8(true, ab0, true, bb0, init_b, false);
        const wmma_v8i rb = STRIX_HIP_WMMA_IU8(true, ab1, true, bb1, cb, false);

#pragma unroll
        for (unsigned e = 0U; e < 8U; ++e) {
            const float tb = db[e] * group_float(rb[e]);
            sum_out[e] = ta[e] + tb;
        }
    };

    const auto unpack_d4 = [&](const Dword4& d, wmma_v4i& w0, wmma_v4i& w1) {
        unsigned q0, q1, q2, q3, q4, q5, q6, q7;
        g128::unpack_word_u8x4(d.x, q0, q1);
        g128::unpack_word_u8x4(d.y, q2, q3);
        g128::unpack_word_u8x4(d.z, q4, q5);
        g128::unpack_word_u8x4(d.w, q6, q7);
        w0 = wmma_v4i{static_cast<int>(q0), static_cast<int>(q1), static_cast<int>(q2), static_cast<int>(q3)};
        w1 = wmma_v4i{static_cast<int>(q4), static_cast<int>(q5), static_cast<int>(q6), static_cast<int>(q7)};
    };

    // Half-block pipelined Dword4 loads (17 VGPRs total): load_hi overlaps (sub 0,1) while
    // unconditional load_lo(next) overlaps (sub 2,3), keeping SIInsertWaitcnts pipelined.
    struct LoHalf {
        float scale;
        Dword4 q0, q1;
    };
    struct HiHalf {
        Dword4 q2, q3;
    };
    const auto load_lo = [&](unsigned lg, LoHalf& lo) {
        const auto* packed = w_row + (g_base + lg) * g128::kBlockBytes;
        __builtin_memcpy(&lo.scale, packed, sizeof(float));
        lo.q0 = *reinterpret_cast<const Dword4*>(packed + 4U);
        lo.q1 = *reinterpret_cast<const Dword4*>(packed + 20U);
    };
    const auto load_hi = [&](unsigned lg, HiHalf& hi) {
        const auto* packed = w_row + (g_base + lg) * g128::kBlockBytes;
        hi.q2 = *reinterpret_cast<const Dword4*>(packed + 36U);
        hi.q3 = *reinterpret_cast<const Dword4*>(packed + 52U);
    };
    const auto step = [&]<unsigned Slot>(unsigned lg, const LoHalf& cur_lo, LoHalf& next_lo, unsigned next_lg) {
        HiHalf cur_hi;
        load_hi(lg, cur_hi);
        const unsigned g32_base = 4U * lg;
        float s01[4][8];
        // sub = 0 & 1 interleaved (unpack ONCE across up to 4 sub-batches)
        {
            wmma_v4i b0_0, b0_1, b1_0, b1_1;
            unpack_d4(cur_lo.q0, b0_0, b0_1);
            unpack_d4(cur_lo.q1, b1_0, b1_1);
#pragma unroll
            for (unsigned sb = 0U; sb < 4U; ++sb) {
                if (sb >= sub_batches) break;
                eval_sub_pair_sum(g32_base + 0U, b0_0, b0_1, b1_0, b1_1, sb, s01[sb]);
                if ((sb & 1U) == 1U) { pin_f32x8(s01[sb - 1U]); pin_f32x8(s01[sb]); }
            }
        }
        load_lo(next_lg, next_lo);
        const float scale = cur_lo.scale;
        // sub = 2 & 3 interleaved (unpack ONCE across up to 4 sub-batches)
        {
            wmma_v4i b2_0, b2_1, b3_0, b3_1;
            unpack_d4(cur_hi.q2, b2_0, b2_1);
            unpack_d4(cur_hi.q3, b3_0, b3_1);
#pragma unroll
            for (unsigned sb = 0U; sb < 4U; ++sb) {
                if (sb >= sub_batches) break;
                float s23[8];
                eval_sub_pair_sum(g32_base + 2U, b2_0, b2_1, b3_0, b3_1, sb, s23);
#pragma unroll
                for (unsigned e = 0U; e < 8U; ++e) {
                    const float sum4 = s01[sb][e] + s23[e];
                    const float term = scale * sum4;
                    acc[Slot][sb][e] = acc[Slot][sb][e] + term;
                }
                if ((sb & 1U) == 1U) { pin_f32x8(acc[Slot][sb - 1U]); pin_f32x8(acc[Slot][sb]); }
            }
        }
    };

    LoHalf lo[2];
    load_lo(0U, lo[0]);
#pragma unroll 1
    for (unsigned lg = 0U; lg < phase_g128; lg += 2U) {
        const unsigned next1 = (lg + 1U < phase_g128) ? (lg + 1U) : lg;
        step.template operator()<0U>(lg, lo[0], lo[1], next1);
        if (lg + 1U < phase_g128) {
            const unsigned next2 = (lg + 2U < phase_g128) ? (lg + 2U) : (lg + 1U);
            step.template operator()<1U>(lg + 1U, lo[1], lo[0], next2);
        }
    }
}

template<unsigned Waves>
__global__ __launch_bounds__(32U * Waves) __attribute__((amdgpu_waves_per_eu(8, 8)))
void project_prefill_wmma_int4_g128_stage64(
    const unsigned char* gate, const unsigned char* up, PrefillRows view,
    unsigned hidden, unsigned outputs, float swiglu_limit) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    constexpr unsigned Outs = 8U * Waves;
    constexpr unsigned PhaseGroups128 = 6U;
    constexpr unsigned PhaseGroups = 4U * PhaseGroups128;  // 24 groups = 768 elements -> 60.0 KiB LDS
    static_assert(sizeof(WmmaRowsStage64<PhaseGroups>) == 61440U);
    const auto& csr = view.csr;
    const unsigned bx = blockIdx.y, by = blockIdx.x;
    if ((wmma_a8_status(view) & ~projection_nonfinite) || bx >= csr.summary[2]) return;
    const unsigned batch_begin = csr.begins[bx], count = csr.begins[bx + 1U] - batch_begin;
    const unsigned expert = csr.experts[bx];
    __shared__ union {
        WmmaRowsStage64<PhaseGroups> s;
        float tile[2][2U * wmma_batch][Outs];
    } lds;
    __shared__ unsigned row_of[4U * wmma_batch], slot_of[4U * wmma_batch];
    const unsigned sub_batches = (count + wmma_batch - 1U) / wmma_batch;
    if (threadIdx.x < count) {
        row_of[threadIdx.x] = csr.rows[batch_begin + threadIdx.x];
        slot_of[threadIdx.x] = csr.slots[batch_begin + threadIdx.x];
    }
    __syncthreads();
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5U)));
    const unsigned i = lane & 15U, h = lane >> 4U;
    const unsigned m = wave & 1U, t = wave >> 1U;
    const unsigned tile_base = by * Outs, out = tile_base + 16U * t + i;
    const unsigned groups128 = hidden / g128::kGroupSize;
    const auto* w_row = (m == 0U ? gate : up) +
                        (static_cast<unsigned long long>(expert) * outputs + out) * groups128 * g128::kBlockBytes;
    constexpr unsigned Quads = Outs / 32U;
    const bool write_output = view.output.base != nullptr;
    float acc[2][4][8];
#pragma unroll
    for (unsigned p = 0U; p < 2U; ++p)
#pragma unroll
        for (unsigned sb = 0U; sb < 4U; ++sb)
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) acc[p][sb][e] = 0.0F;
#pragma unroll 1
    for (unsigned g0 = 0U; g0 < groups128; g0 += PhaseGroups128) {
        if (g0 != 0U) __syncthreads();
        const unsigned phase_g128 = min(groups128 - g0, PhaseGroups128);
        const unsigned k_off = g0 * g128::kGroupSize;
        const unsigned g32_off = g0 * 4U;
        wmma_stage_rows64<PhaseGroups>(lds.s, count, sub_batches, phase_g128 * 4U, 32U * Waves,
            [&](unsigned a) { return at(view.codes, row_of[a]) + k_off; },
            [&](unsigned a) { return at(view.deltas, row_of[a]) + g32_off; },
            [&](unsigned a) { return at(view.sums, row_of[a]) + g32_off; });
        __syncthreads();
        int4_g128_chains_s64_phase<PhaseGroups>(w_row, g0, phase_g128, lds.s, sub_batches, i, h, acc);
    }
#pragma unroll
    for (unsigned sb = 0U; sb < 4U; ++sb)
#pragma unroll
        for (unsigned e = 0U; e < 8U; ++e) acc[0][sb][e] = acc[0][sb][e] + acc[1][sb][e];
    const auto run_epilogue_half = [&](unsigned ep_first, const float (&r0)[8], const float (&r1)[8]) {
        const unsigned ep_rem = count - ep_first;
        const unsigned ep_count = ep_rem < 2U * wmma_batch ? ep_rem : 2U * wmma_batch;
        __syncthreads();
#pragma unroll
        for (unsigned e = 0U; e < 8U; ++e) {
            if (2U * e + h < ep_count) lds.tile[m][2U * e + h][16U * t + i] = r0[e];
            if (wmma_batch + 2U * e + h < ep_count) lds.tile[m][wmma_batch + 2U * e + h][16U * t + i] = r1[e];
        }
        __syncthreads();
        for (unsigned job = wave; job < ep_count * Quads; job += Waves) {
            const unsigned a = job / Quads, quad = job % Quads, tile_index = tile_base / 32U + quad;
            const auto r = row_of[ep_first + a], slot = slot_of[ep_first + a];
            float* output = write_output ? at(view.output, r) : nullptr;
            const unsigned feature = tile_index * 32U + lane, at_slot = slot * 2U * outputs + feature;
            const float g = lds.tile[0][a][32U * quad + lane], u = lds.tile[1][a][32U * quad + lane];
            const auto clamped = strix::moe::swiglu_clamp(g, u, swiglu_limit);
            const float hv = (clamped.gate / (1.0F + expf(-clamped.gate))) * clamped.up;
            if (write_output) output[at_slot + outputs] = u;
            const unsigned bad = static_cast<unsigned>(__ballot(!isfinite(g) || !isfinite(u) || !isfinite(hv)));
            if (bad != 0U) {
                if (write_output) output[at_slot] = g;
                if (lane == 0U) {
                    atomicOr(at(view.status, r), projection_nonfinite);
                    atomicOr(csr.summary, projection_nonfinite);
                }
                continue;
            }
            float x = fabsf(hv);
            for (int stride = 16; stride != 0; stride /= 2) x = fmaxf(x, strix::hip_wave32_dpp::xor32(x, stride));
            const bool tiny = x > 0.0F && x < 0x1p-119F;
            const float delta = x == 0.0F || tiny ? 1.0F : divide_rne(x, 127.0F);
            const float rounded = tiny ? 0.0F : rintf(divide_rne(hv, delta));
            const int code = static_cast<int>(fminf(127.0F, fmaxf(-127.0F, rounded)));
            int sum = code;
            for (int stride = 16; stride != 0; stride /= 2) sum += strix::hip_wave32_dpp::xor32(sum, stride);
            if (write_output) output[at_slot] = hv;
            at(view.down_codes, r)[slot * outputs + feature] = static_cast<signed char>(code);
            if (lane == 0U) {
                at(view.down_deltas, r)[slot * (outputs / 32U) + tile_index] = delta;
                at(view.down_sums, r)[slot * (outputs / 32U) + tile_index] = sum;
            }
        }
    };
    run_epilogue_half(0U, acc[0][0], acc[0][1]);
    if (count > 2U * wmma_batch) run_epilogue_half(2U * wmma_batch, acc[0][2], acc[0][3]);
}

template<unsigned Waves, bool Round = false, bool Compact = false>
__global__ __launch_bounds__(32U * Waves) __attribute__((amdgpu_waves_per_eu(8, 8)))
void down_prefill_wmma_int4_g128_stage64(
    const unsigned char* weights, PrefillRows view, unsigned hidden, unsigned width) {
    namespace g128 = strix::moe_core::int4_g128_a8;
    constexpr unsigned Outs = 16U * Waves;
    constexpr unsigned PhaseGroups128 = 6U;
    constexpr unsigned PhaseGroups = 4U * PhaseGroups128;  // 24 groups = 768 elements -> 60.0 KiB LDS
    static_assert(sizeof(WmmaRowsStage64<PhaseGroups>) == 61440U);
    const auto& csr = view.csr;
    const unsigned bx = blockIdx.y, by = blockIdx.x;
    if (wmma_a8_status(view) || bx >= csr.summary[2]) return;
    const unsigned batch_begin = csr.begins[bx], count = csr.begins[bx + 1U] - batch_begin;
    const unsigned expert = csr.experts[bx];
    __shared__ WmmaRowsStage64<PhaseGroups> s;
    __shared__ unsigned row_of[4U * wmma_batch], slot_of[4U * wmma_batch];
    const unsigned sub_batches = (count + wmma_batch - 1U) / wmma_batch;
    if (threadIdx.x < count) {
        row_of[threadIdx.x] = csr.rows[batch_begin + threadIdx.x];
        slot_of[threadIdx.x] = csr.slots[batch_begin + threadIdx.x];
    }
    __syncthreads();
    const unsigned groups = width / 32U;
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wave = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5U)));
    const unsigned i = lane & 15U, h = lane >> 4U;
    const unsigned row = by * Outs + 16U * wave + i;
    const unsigned groups128 = width / g128::kGroupSize;
    const auto* w_row = weights + (static_cast<unsigned long long>(expert) * hidden + row) * groups128 * g128::kBlockBytes;
    float acc[2][4][8];
#pragma unroll
    for (unsigned p = 0U; p < 2U; ++p)
#pragma unroll
        for (unsigned sb = 0U; sb < 4U; ++sb)
#pragma unroll
            for (unsigned e = 0U; e < 8U; ++e) acc[p][sb][e] = 0.0F;
#pragma unroll 1
    for (unsigned g0 = 0U; g0 < groups128; g0 += PhaseGroups128) {
        if (g0 != 0U) __syncthreads();
        const unsigned phase_g128 = min(groups128 - g0, PhaseGroups128);
        const unsigned k_off = g0 * g128::kGroupSize;
        const unsigned g32_off = g0 * 4U;
        wmma_stage_rows64<PhaseGroups>(s, count, sub_batches, phase_g128 * 4U, 32U * Waves,
            [&](unsigned a) { return at(view.down_codes, row_of[a]) + slot_of[a] * width + k_off; },
            [&](unsigned a) { return at(view.down_deltas, row_of[a]) + slot_of[a] * groups + g32_off; },
            [&](unsigned a) { return at(view.down_sums, row_of[a]) + slot_of[a] * groups + g32_off; });
        __syncthreads();
        int4_g128_chains_s64_phase<PhaseGroups>(w_row, g0, phase_g128, s, sub_batches, i, h, acc);
    }
#pragma unroll
    for (unsigned sb = 0U; sb < 4U; ++sb) {
        if (sb >= sub_batches) break;
#pragma unroll
        for (unsigned e = 0U; e < 8U; ++e) {
            const unsigned a = sb * wmma_batch + 2U * e + h;
            if (a < count) {
                const float val = acc[0][sb][e] + acc[1][sb][e];
                auto* const raw = at(view.rawdots, row_of[a]);
                const unsigned index = slot_of[a] * hidden + row;
                if constexpr (Compact)
                    ::strix::moe_route_bf16_store(reinterpret_cast<std::uint16_t*>(raw), index, val);
                else
                    raw[index] = Round ? strix::ops::glu::epilogue<strix::ops::glu::Round::bf16>(val, nullptr, row) : val;
            }
        }
    }
}
