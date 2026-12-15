// Routed-expert prompt rows of a bound rot-lut pack on the grouped FP16 WMMA tile (moe-rotlut-f16-prompt-v1; plan and
// identity: strix/moe_rot_lut_prompt_plan.hpp). Included by hip_moe_q4k_a8_known_rows.hip beside qwen_grouped_tiles.inc
// and the GSQ FP16 tiles, inside its anonymous namespace.
//
// The pass is the K-quant envelope's: the FP16 prologue (row status, route checks, the row exponent s with
// peak * 2^s in [2^13, 2^14)), one CSR over its (row, slot) assignments, gate/up and down tiles of 64 or 128
// assignments of one expert (F16Tile, f16_pipeline, f16_step_rows: K steps of 64 ascending, K16 planes ascending,
// FP32 accumulation over the whole K), the SwiGLU / max |h| / fail-closed epilogue and the raw slot dots of the
// unchanged merge. What the pack changes:
//   weights   staged by moe_core::GroupedRotLutF16 (register form of the format's FP16 table), tiles read from the
//             pack's resident copy; each output takes its FP32 row scale once, after the exact unscale;
//   inputs    the pack rows hold W R^T, so gate/up read R x and the down reads R h: two one-wave launches write the
//             rotated rows as FP16 images (core::iu4r::rotate256_lane8, the bits of core::iu4r::rotate256), scaled by
//             2^(s - 3) (a rotated value is at most 16 x the peak);
//               rot_lut_f16_rotate_hidden   BF16 prompt rows -> the envelope's A16 image pool
//               rot_lut_f16_rotate_slots    FP32 h of every (row, slot) -> FP16 in the spare second half of the slot
//             and both tiles stage A as copies of those halves.
// No LDS table, no gather, no stored weight is read.
struct RotLutF16Bank {
    const unsigned char* tiles;       // experts x outputs rows of K / 256 tiles
    const float* row_scale;           // experts x outputs
    const std::uint32_t* tables;      // eight level-table words per expert
};
namespace rot_lut_prompt = ::strix::moe_rot_lut_prompt;
template<unsigned Tune> inline constexpr bool rot_lut_f16_tune=Tune==16U||Tune==18U;

// One 256-block of one prompt row: lane l holds x[8 l .. 8 l + 7]. Grid (hidden / 256, rows), 32 threads.
__global__ __launch_bounds__(32) void rot_lut_f16_rotate_hidden(PrefillRows v,uint4* a16,unsigned hidden) {
    const unsigned r=blockIdx.y,lane=threadIdx.x,k=32U*blockIdx.x+lane;
    const uint4 words=reinterpret_cast<const uint4*>(at(v.input,r))[k];
    const unsigned packed[4]{words.x,words.y,words.z,words.w};
    float x[8];
#pragma unroll
    for(unsigned q=0;q<4U;++q) {
        x[2U*q]=__uint_as_float(packed[q]<<16U);
        x[2U*q+1U]=__uint_as_float(packed[q]&0xffff0000U);
    }
    ::strix::core::iu4r::rotate256_lane8(x,lane);
    const float s=ldexpf(1.0F,rot_lut_prompt::staged_exponent(at(v.sums,r)[0]));
    a16[static_cast<std::size_t>(r)*(hidden/8U)+k]={f16_pair(x[0]*s,x[1]*s),f16_pair(x[2]*s,x[3]*s),
        f16_pair(x[4]*s,x[5]*s),f16_pair(x[6]*s,x[7]*s)};
}
// One 256-block of one slot's activation h (slot * 2 * width + block * 256 ..) -> FP16 halves at the same index of the
// slot's second half (slot * 2 * width + width floats on). Grid (top_k * width / 256, rows), 32 threads.
__global__ __launch_bounds__(32) void rot_lut_f16_rotate_slots(PrefillRows v,unsigned width) {
    const unsigned r=blockIdx.y,lane=threadIdx.x,blocks=width/256U,slot=blockIdx.x/blocks,k=32U*(blockIdx.x%blocks)+lane;
    float* base=at(v.output,r)+2ULL*slot*width;
    float x[8];
#pragma unroll
    for(unsigned j=0;j<8U;++j)x[j]=base[8U*k+j];
    ::strix::core::iu4r::rotate256_lane8(x,lane);
    const float s=ldexpf(1.0F,rot_lut_prompt::staged_exponent(
        f16_exponent(__uint_as_float(static_cast<unsigned>(at(v.down_sums,r)[slot])))));
    unsigned* out=reinterpret_cast<unsigned*>(base+width)+4U*k;
    out[0]=f16_pair(x[0]*s,x[1]*s);out[1]=f16_pair(x[2]*s,x[3]*s);out[2]=f16_pair(x[4]*s,x[5]*s);out[3]=f16_pair(x[6]*s,x[7]*s);
}
// 16 bytes at a 4-byte aligned address (the slot image), as a global-address load.
__device__ __forceinline__ uint4 rot_lut_f16_load(const void* p) {
    typedef unsigned Word4 __attribute__((ext_vector_type(4), aligned(4)));
    const Word4 w=*reinterpret_cast<const __attribute__((address_space(1))) Word4*>(reinterpret_cast<std::uintptr_t>(p));
    return {w.x,w.y,w.z,w.w};
}
// Gate/up of one CSR batch for Columns / 2 outputs of both banks (the shape of project_quantized_prefill_f16g with the
// A16 image): B columns 0 .. Columns / 2 - 1 are gate outputs, the rest the same up outputs, so one lane holds g and u
// of the same (row, output). a16: rot_lut_f16_rotate_hidden's image.
template<unsigned Bits,unsigned Tune>
__global__ __launch_bounds__(F16Tile<Tune>::Threads) void project_quantized_prefill_f16r(RotLutF16Bank gate,RotLutF16Bank up,PrefillRows view,
    unsigned hidden,unsigned outputs,const uint4* a16) {
    static_assert(rot_lut_f16_tune<Tune>);
    using T=F16Tile<Tune>;
    constexpr unsigned Batch=T::Batch,Columns=T::Columns,Outputs=Columns/2U,TPC=T::TPC,AChunks=T::AChunks;
    using B=::strix::moe_core::GroupedRotLutF16<Bits,TPC>;
    const unsigned batch=blockIdx.y,tile=blockIdx.x;
    const auto& csr=view.csr;
    if((csr.summary[0]&~projection_nonfinite)||batch>=csr.summary[2])return;
    const unsigned begin=csr.begins[batch],count=csr.begins[batch+1U]-begin,expert=csr.experts[batch];
    using Stage=F16Stage<Batch,Columns,T::LTune>;
    __shared__ __align__(16) Stage sb[1];
    __shared__ F16Rows<Batch> rows;
    const unsigned t=threadIdx.x;
    if(t<Batch) {
        const bool live=t<count;const unsigned r=live?csr.rows[begin+t]:0U;
        rows.row[t]=r;rows.slot[t]=live?csr.slots[begin+t]:0U;
        rows.exponent[t]=live?rot_lut_prompt::staged_exponent(at(view.sums,r)[0]):0;
    }
    __syncthreads();
    const unsigned steps=hidden/64U;
    const unsigned char* a_src[AChunks];bool a_live[AChunks];unsigned a_row[AChunks],a_half[AChunks];
#pragma unroll
    for(unsigned j=0;j<AChunks;++j) {
        const unsigned c=t+T::Threads*j;
        a_row[j]=c/8U;a_half[j]=8U*(c%8U);a_live[j]=a_row[j]<count;
        a_src[j]=reinterpret_cast<const unsigned char*>(a16+static_cast<std::size_t>(rows.row[a_row[j]])*(hidden/8U))+2U*a_half[j];
    }
    // B: column t % Columns, halves 64 / TPC * part .. of each step.
    const unsigned b_col=t%Columns,b_part=t/Columns,b_out=tile*Outputs+(b_col%Outputs);
    const RotLutF16Bank& bank=b_col<Outputs?gate:up;
    const unsigned char* b_row=bank.tiles+(static_cast<unsigned long long>(expert)*outputs+b_out)*B::Storage::row_bytes(hidden);
    const auto table=B::load_table(bank.tables+static_cast<std::size_t>(expert)*B::kTableWords);
    struct Regs { uint4 a[AChunks]{}; typename B::Raw b{}; };
    const auto fetch=[&](unsigned step,Regs& r) {
#pragma unroll
        for(unsigned j=0;j<AChunks;++j)if(a_live[j])r.a[j]=f16_load(a_src[j]+128U*step);
        B::fetch(b_row,step,b_part,r.b);
    };
    const auto stage=[&](unsigned step,const Regs& r,unsigned buf) {
        Stage& st=sb[buf];
        uint4 b[B::Chunks];
        B::convert(r.b,step,b_part,table,b);
#pragma unroll
        for(unsigned j=0;j<AChunks;++j)*st.a16(a_row[j],a_half[j])=r.a[j];
#pragma unroll
        for(unsigned q=0;q<B::Chunks;++q)*st.b16(b_col,(64U/TPC)*b_part+8U*q)=b[q];
    };
    const unsigned lane=t&31U,wave=t/32U,i=lane&15U,h=lane>>4U,rh=wave/T::Groups,cg=wave%T::Groups;
    const unsigned rbase=64U*rh,mb=count>rbase?min(4U,(count-rbase+15U)/16U):0U;
    const unsigned cols[2]{16U*cg,Outputs+16U*cg};
    f32x8 acc[4][2]={};
    f16_pipeline<Tune,Regs>(steps,fetch,stage,[&](unsigned){f16_step_rows(sb[0],rbase,mb,cols,i,acc);});
    const unsigned out=tile*Outputs+16U*cg+i;
    const std::size_t scale_at=static_cast<std::size_t>(expert)*outputs+out;
    const float gate_scale=gate.row_scale[scale_at],up_scale=up.row_scale[scale_at];
#pragma unroll
    for(unsigned mi=0;mi<4U;++mi)if(mi<mb)
#pragma unroll
    for(unsigned e=0;e<8U;++e) {
        const unsigned a=rbase+16U*mi+2U*e+h;
        const bool live=a<count;
        const unsigned r=rows.row[live?a:0U],slot=rows.slot[live?a:0U];
        const float unscale=ldexpf(1.0F,-rows.exponent[live?a:0U]);
        const float g=(acc[mi][0][e]*unscale)*gate_scale,u=(acc[mi][1][e]*unscale)*up_scale;
        const float hv=(g/(1.0F+expf(-g)))*u;
        const bool bad=!isfinite(g)||!isfinite(u)||!isfinite(hv);
        if(live)at(view.output,r)[slot*2U*outputs+out]=hv;
        float m=fabsf(hv);
        for(int stride=8;stride!=0;stride/=2)m=fmaxf(m,strix::hip_wave32_dpp::xor32(m, stride));
        if(live&&i==0U)atomicMax(reinterpret_cast<unsigned*>(at(view.down_sums,r))+slot,__float_as_uint(m));
        if(live&&bad){atomicOr(at(view.status,r),projection_nonfinite);atomicOr(csr.summary,projection_nonfinite);}
    }
}
// Down of one CSR batch for Columns hidden outputs, K = width (the shape of down_prefill_f16g with an A image): A is
// staged as a copy of rot_lut_f16_rotate_slots's halves. RouteBf16: each raw slot dot is stored as the shared BF16
// slot image (strix::moe_route_bf16_store) at the same index; the caller's ordered merge widens it back.
template<unsigned Bits,unsigned Tune,bool RouteBf16=false>
__global__ __launch_bounds__(F16Tile<Tune>::Threads) void down_prefill_f16r(RotLutF16Bank down,PrefillRows view,unsigned hidden,unsigned width) {
    static_assert(rot_lut_f16_tune<Tune>);
    using T=F16Tile<Tune>;
    constexpr unsigned Batch=T::Batch,Columns=T::Columns,TPC=T::TPC,AParts=Batch*4U/T::Threads;
    using B=::strix::moe_core::GroupedRotLutF16<Bits,TPC>;
    const unsigned batch=blockIdx.y,tile=blockIdx.x;
    const auto& csr=view.csr;
    if(csr.summary[0]||batch>=csr.summary[2])return;
    const unsigned begin=csr.begins[batch],count=csr.begins[batch+1U]-begin,expert=csr.experts[batch];
    using Stage=F16Stage<Batch,Columns,T::LTune>;
    __shared__ __align__(16) Stage sb[1];
    __shared__ F16Rows<Batch> rows;
    const unsigned t=threadIdx.x;
    if(t<Batch) {
        const bool live=t<count;const unsigned r=live?csr.rows[begin+t]:0U,slot=live?csr.slots[begin+t]:0U;
        rows.row[t]=r;rows.slot[t]=slot;
        rows.exponent[t]=live?rot_lut_prompt::staged_exponent(
            f16_exponent(__uint_as_float(static_cast<unsigned>(at(view.down_sums,r)[slot])))):0;
    }
    __syncthreads();
    const unsigned steps=width/64U;
    // A per part and step: 16 halves (two 16-byte words) of the slot's rotated image.
    const unsigned char* a_src[AParts];bool a_live[AParts];unsigned a_row[AParts],a_part[AParts];
#pragma unroll
    for(unsigned j=0;j<AParts;++j) {
        const unsigned c=t+T::Threads*j;
        a_row[j]=c/4U;a_part[j]=c%4U;a_live[j]=a_row[j]<count;
        a_src[j]=reinterpret_cast<const unsigned char*>(at(view.output,rows.row[a_row[j]])+2ULL*rows.slot[a_row[j]]*width+width)+
            32U*a_part[j];
    }
    const unsigned b_col=t%Columns,b_part=t/Columns;
    const unsigned char* b_row=down.tiles+(static_cast<unsigned long long>(expert)*hidden+tile*Columns+b_col)*B::Storage::row_bytes(width);
    const auto table=B::load_table(down.tables+static_cast<std::size_t>(expert)*B::kTableWords);
    struct Regs { uint4 a[AParts][2]{}; typename B::Raw b{}; };
    const auto fetch=[&](unsigned step,Regs& r) {
#pragma unroll
        for(unsigned j=0;j<AParts;++j)if(a_live[j]) {
            r.a[j][0]=rot_lut_f16_load(a_src[j]+128U*step);
            r.a[j][1]=rot_lut_f16_load(a_src[j]+128U*step+16U);
        }
        B::fetch(b_row,step,b_part,r.b);
    };
    const auto stage=[&](unsigned step,const Regs& r,unsigned buf) {
        Stage& st=sb[buf];
        uint4 b[B::Chunks];
        B::convert(r.b,step,b_part,table,b);
#pragma unroll
        for(unsigned j=0;j<AParts;++j){*st.a16(a_row[j],16U*a_part[j])=r.a[j][0];*st.a16(a_row[j],16U*a_part[j]+8U)=r.a[j][1];}
#pragma unroll
        for(unsigned q=0;q<B::Chunks;++q)*st.b16(b_col,(64U/TPC)*b_part+8U*q)=b[q];
    };
    const unsigned lane=t&31U,wave=t/32U,i=lane&15U,h=lane>>4U,rh=wave/T::Groups,cg=wave%T::Groups;
    const unsigned rbase=64U*rh,mb=count>rbase?min(4U,(count-rbase+15U)/16U):0U;
    const unsigned cols[2]{32U*cg,32U*cg+16U};
    f32x8 acc[4][2]={};
    f16_pipeline<Tune,Regs>(steps,fetch,stage,[&](unsigned){f16_step_rows(sb[0],rbase,mb,cols,i,acc);});
    const unsigned column=tile*Columns+32U*cg+i;
    const std::size_t scale_at=static_cast<std::size_t>(expert)*hidden+column;
    const float scale0=down.row_scale[scale_at],scale1=down.row_scale[scale_at+16U];
#pragma unroll
    for(unsigned mi=0;mi<4U;++mi)if(mi<mb)
#pragma unroll
    for(unsigned e=0;e<8U;++e) {
        const unsigned a=rbase+16U*mi+2U*e+h;
        if(a>=count)continue;
        const float unscale=ldexpf(1.0F,-rows.exponent[a]);
        const std::uint64_t index=static_cast<std::uint64_t>(rows.slot[a])*hidden+column;
        const float d0=(acc[mi][0][e]*unscale)*scale0,d1=(acc[mi][1][e]*unscale)*scale1;
        if constexpr(RouteBf16) {  // one packed word per lane at the 32-column group; a depends only on the half-wave
            auto* words=reinterpret_cast<std::uint16_t*>(at(view.rawdots,rows.row[a]));
            strix::moe_route_bf16_store_pair(words,index-i,i,d0,d1);
        } else {
            float* out=at(view.rawdots,rows.row[a])+index;
            out[0]=d0;out[16]=d1;
        }
    }
}
