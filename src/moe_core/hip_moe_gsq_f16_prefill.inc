// GSQ routed experts in the fast prefill profile (fast-prefill-f16wmma-v1). Included by
// hip_moe_q4k_a8_known_rows.hip after hip_moe_gsq_weights.inc (the weight decoders), inside its anonymous namespace.
//
// The GSQ gate/up and down weights enter the FP16 WMMA tiles of project_quantized_prefill_f16x / down_prefill_f16x under
// the profile's rule: each weight value is formed in FP32 as the GSQ group decomposition defines it and rounded
// once to FP16 inside the kernel. Everything else is those kernels': CSR batches (64, or 128 with tune bit 1),
// the A staging (BF16 input scaled by 2^s and rounded to FP16, or the prologue's FP16 image with bit 4; h scaled
// per (row, slot) and rounded while the down kernel stages it), K steps of 64 ascending with K16 planes ascending,
// the WMMAs per output, FP32 accumulation over the whole K, the SwiGLU / max |h| / fail-closed epilogue and the
// raw slot dots. So, on weights both formats can hold, a GSQ kernel writes the bytes of the production kernel
// (tests/hip_moe_wmma_prefill_tests.hip "gsq": Q2_0 down vs the same values as Q8_0 blocks, Q2_0 gate/up vs Q4_K
// blocks with sc = m = 1 and dmin = d > 0).
//
// Q2_0 (type 42): 18-byte blocks of 64 weights (FP16 d, 16 code bytes; weight k at bits 2(k%4) of byte k/4),
// value d * float(q - 1), one block per K64 step. Every value is an FP16 value (q - 1 in {-1, 0, 1, 2}): the
// rounding is exact except 2d beyond the FP16 range (infinity; g, u or the raw dot is then non-finite and the
// row fails closed). Rows hold an even block count (K % 128 == 0), so an even block starts at a dword and an odd
// one two bytes after a dword: a thread loads the five dwords from the block's dword-aligned start.
// Conversion: the four values of a block (q = 0..3) are formed once per thread and step; their low and high bytes
// make two dword tables, and one v_perm with selector bytes (c0, c0 + 4, c1, c1 + 4) returns the FP16 pair of codes
// c0, c1 (~2 VALU per weight, no FP32 work per weight).
//
// Tunes: bits 1 (batch-major) and 4 (A16 image) as production; diagnostic bits 256 (no WMMA), 512 (raw words
// staged), 1024 (no global loads). The layout-only bits 0, 2, 3 and the dequantization bit 6 have no GSQ form and
// map to the default layout (results are the same bytes either way).
//
// DA16 (the GSQ form of STRIX_QPF2K_MOE_DA16): the down stages A = h as FP32 words scaled per (row, slot) and rounded to
// FP16 in every one of its hidden / Columns tile CTAs of a batch (4 B read and one conversion per value per tile). With
// the trait, the last gate/up tile of the batch writes those halves once into the shared DA16 image
// (da16_write_batch_image: same FP32 words, same 2^s from f16_exponent(final max |h|), same f16_from_f32 rounding) and the
// down stages A as a copy of the image (2 B per value, no conversion). Its LDS operands are the base's halves, so h,
// max |h|, raw slot dots, status and summary are the base's bytes (EXACT). The image is read only when the base down would
// run (same guard); diagnostic tunes (256 / 512 / 1024) keep the base form.
template<unsigned Tune> inline constexpr bool gsq_f16_da16_tune=(Tune&(256U|512U|1024U))==0U;
// Gate/up of one CSR batch for Columns/2 outputs of both matrices (project_quantized_prefill_f16x with GSQ weights).
// DA16: then the arrival count on arrive[batch]; the last tile of the batch writes the batch's FP16 down image.
template<std::uint32_t G,unsigned Tune,bool DA16=false>
__global__ __launch_bounds__(F16Tile<Tune>::Threads) void project_quantized_prefill_f16g(const unsigned char* gate,const unsigned char* up,PrefillRows view,
    unsigned hidden,unsigned outputs,const uint4* a16,unsigned* arrive=nullptr,uint4* image=nullptr) {
    static_assert(!DA16||gsq_f16_da16_tune<Tune>);
    constexpr bool H32=G==moe_core::h32::gguf_type;
    constexpr auto Storage=H32?gsq_a8::type_iq4_nl:G;
    static_assert(!(H32&&DA16));  // the DA16 image holds unrotated h halves
    using T=F16Tile<Tune>;
    // H32: without the A16 image (bit 4, value 16) the rotation runs here on the widened operands before staging FP16;
    // with it the prologue wrote the rotated, scaled halves once per row (f16_prefill_prologue<true>, same butterfly,
    // scale and rounding) and they are staged as copies (EXACT vs bit 4 off). No DA16 image (it holds unrotated h halves).
    // The batch-major tile (bit 1, value 2) only changes which assignments share a CTA (lane groups of a row are the same).
    static_assert(!H32 || (Tune & ~::strix::moe_q4k_a8::known_rows::h32_f16_tune_mask) == 0U);
    // Rotation can increase the peak by sqrt(32). One extra exponent bit
    // of headroom keeps the scaled peak below FP16 overflow.
    constexpr unsigned Batch=T::Batch,Columns=T::Columns,Outputs=Columns/2U,TPC=T::TPC,AChunks=T::AChunks;
    using B=typename QwenGsqCore<Storage>::WeightDecode::template Block<TPC>;
    const unsigned batch=blockIdx.y,tile=blockIdx.x;
    const auto& csr=view.csr;
    if((csr.summary[0]&~projection_nonfinite)||batch>=csr.summary[2])return;
    const unsigned begin=csr.begins[batch],count=csr.begins[batch+1U]-begin,expert=csr.experts[batch];
    using Stage=F16Stage<Batch,Columns,T::LTune>;
    __shared__ __align__(16) Stage sb[1];
    __shared__ F16Rows<Batch> rows;
    __shared__ unsigned tables[B::table_bytes?B::table_bytes/4U:1U];
    const unsigned t=threadIdx.x;
    B::load_tables(tables,t,T::Threads);
    if(t<Batch) {
        const bool live=t<count;const unsigned r=live?csr.rows[begin+t]:0U;
        rows.row[t]=r;rows.slot[t]=live?csr.slots[begin+t]:0U;rows.exponent[t]=live?(at(view.sums,r)[0] - (H32 ? 1 : 0)):0;
    }
    __syncthreads();
    const unsigned steps=hidden/64U;
    const unsigned char* a_src[AChunks];float a_scale[AChunks];bool a_live[AChunks];unsigned a_row[AChunks],a_half[AChunks];
#pragma unroll
    for(unsigned j=0;j<AChunks;++j) {
        const unsigned c=t+T::Threads*j;
        a_row[j]=c/8U;a_half[j]=8U*(c%8U);a_live[j]=a_row[j]<count;
        a_scale[j]=ldexpf(1.0F,rows.exponent[a_row[j]]);
        a_src[j]=(Tune&16U)?reinterpret_cast<const unsigned char*>(a16+static_cast<std::size_t>(rows.row[a_row[j]])*(hidden/8U))+2U*a_half[j]:
            reinterpret_cast<const unsigned char*>(at(view.input,rows.row[a_row[j]]))+2U*a_half[j];
    }
    // B: column t % Columns (gate outputs, then the same up outputs), halves 64/TPC*part.. of each step's block.
    const unsigned b_col=t%Columns,b_part=t/Columns;
    constexpr unsigned BChunks=8U/TPC;
    const unsigned char* b_row=(b_col<Outputs?gate:up)+
        (static_cast<unsigned long long>(expert)*outputs+tile*Outputs+(b_col%Outputs))*gsq_a8::row_bytes(Storage,hidden);
    struct Regs { uint4 a[AChunks]{}; typename B::Raw b{}; };
    struct Cvt { uint4 a[AChunks],b[BChunks]; };
    const auto fetch=[&](unsigned step,Regs& r) {
        if constexpr((Tune&1024U)!=0U)return;
#pragma unroll
        for(unsigned j=0;j<AChunks;++j)if(a_live[j])r.a[j]=f16_load(a_src[j]+128U*step);
        B::fetch(b_row,step,b_part,r.b);
    };
    const auto stage=[&](unsigned step,const Regs& r,unsigned buf) {
        Stage& st=sb[buf];
        if constexpr((Tune&512U)!=0U) {
#pragma unroll
            for(unsigned j=0;j<AChunks;++j)*st.a16(a_row[j],a_half[j])=r.a[j];
#pragma unroll
            for(unsigned q=0;q<BChunks;++q)*st.b16(b_col,(64U/TPC)*b_part+8U*q)=B::raw4(r.b);
            return;
        }
        Cvt cv;
#pragma unroll

        for(unsigned j=0;j<AChunks;++j) {
            if constexpr(H32&&(Tune&16U)==0U) {
                const auto words=r.a[j];
                const unsigned packed[4]{words.x,words.y,words.z,words.w};
                float v[8];
#pragma unroll
                for(unsigned q=0;q<4U;++q) {
                    v[2U*q]=__uint_as_float(packed[q]<<16U);
                    v[2U*q+1U]=__uint_as_float(packed[q]&0xffff0000U);
                }
                moe_core::h32::butterfly(v,a_half[j]%32U);
                const float s=a_scale[j];
                cv.a[j]={f16_pair(v[0]*s,v[1]*s),f16_pair(v[2]*s,v[3]*s),
                         f16_pair(v[4]*s,v[5]*s),f16_pair(v[6]*s,v[7]*s)};
            } else cv.a[j]=(Tune&16U)?r.a[j]:f16_from_bf16(r.a[j],a_scale[j]);
        }
        B::convert(r.b,step,b_part,tables,cv.b);
#pragma unroll
        for(unsigned j=0;j<AChunks;++j)*st.a16(a_row[j],a_half[j])=cv.a[j];
#pragma unroll
        for(unsigned q=0;q<BChunks;++q)*st.b16(b_col,(64U/TPC)*b_part+8U*q)=cv.b[q];
    };
    const unsigned lane=t&31U,wave=t/32U,i=lane&15U,h=lane>>4U,rh=wave/T::Groups,cg=wave%T::Groups;
    const unsigned rbase=64U*rh,mb=count>rbase?min(4U,(count-rbase+15U)/16U):0U;
    const unsigned cols[2]{16U*cg,Outputs+16U*cg};
    f32x8 acc[4][2]={};
    f16_pipeline<Tune,Regs>(steps,fetch,stage,[&](unsigned){if constexpr((Tune&256U)==0U)f16_step_rows(sb[0],rbase,mb,cols,i,acc);});
    const unsigned out=tile*Outputs+16U*cg+i;
#pragma unroll
    for(unsigned mi=0;mi<4U;++mi)if(mi<mb)
#pragma unroll
    for(unsigned e=0;e<8U;++e) {
        const unsigned a=rbase+16U*mi+2U*e+h;
        const bool live=a<count;
        const unsigned r=rows.row[live?a:0U],slot=rows.slot[live?a:0U];
        const float unscale=ldexpf(1.0F,-rows.exponent[live?a:0U]);
        const float g=acc[mi][0][e]*unscale,u=acc[mi][1][e]*unscale;
        const float hv=(g/(1.0F+expf(-g)))*u;
        const bool bad=!isfinite(g)||!isfinite(u)||!isfinite(hv);
        if(live)at(view.output,r)[slot*2U*outputs+out]=hv;
        float m=fabsf(hv);
        for(int stride=8;stride!=0;stride/=2)m=fmaxf(m,strix::hip_wave32_dpp::xor32(m, stride));
        if(live&&i==0U)atomicMax(reinterpret_cast<unsigned*>(at(view.down_sums,r))+slot,__float_as_uint(m));
        if(live&&bad){atomicOr(at(view.status,r),projection_nonfinite);atomicOr(csr.summary,projection_nonfinite);}
    }
    // The writer's words live in the K-loop stage (dead here): the 128-assignment IQ2_S tile has no 516 spare LDS bytes.
    if constexpr(DA16) {
        static_assert(sizeof(Stage)>=4U*(Batch+1U));
        auto* scratch=reinterpret_cast<unsigned*>(sb);
        da16_write_batch_image<Batch>(view,batch,rows,outputs,arrive,image,scratch[Batch],reinterpret_cast<float*>(scratch));
    }
    else{(void)arrive;(void)image;}
}
// Down of one CSR batch for Columns hidden outputs, K = width (down_prefill_f16x with GSQ weights).
// RouteBf16 (route BF16 storage, FAST): each raw slot dot is stored once as the shared BF16 slot image
// (strix::moe_route_bf16_store, the word the DA16 / K-quant writers store) at the same slot/column index; the caller's
// ordered merge widens it back. Every other instruction of the kernel is unchanged.
// DA16: A is staged as a copy of the batch's FP16 image (image[(begin + a) * width / 8 + 8 step + 2 part + q], the halves
// the base converts at this position) instead of the FP32 h words; the K chain, B and the epilogue are unchanged.
template<std::uint32_t D,unsigned Tune,bool RouteBf16=false,bool DA16=false>
__global__ __launch_bounds__(F16Tile<Tune>::Threads) void down_prefill_f16g(const unsigned char* weights,PrefillRows view,unsigned hidden,unsigned width,
    const uint4* image=nullptr) {
    static_assert(!DA16||gsq_f16_da16_tune<Tune>);
    constexpr bool H32=D==moe_core::h32::gguf_type;
    constexpr auto Storage=H32?gsq_a8::type_iq4_nl:D;
    static_assert(!(H32&&DA16));  // H32 rotates the FP32 h words before staging
    using T=F16Tile<Tune>;
    // H32: the rotation runs on the widened operands before staging FP16, so no A16/DA16 image (bit 4); the batch-major
    // tile (bit 1, value 2) only changes which assignments share a CTA (lane groups of a row are the same).
    static_assert(!H32 || (Tune & ~::strix::moe_q4k_a8::known_rows::h32_f16_tune_mask) == 0U);
    // Rotation can increase the peak by sqrt(32). One extra exponent bit
    // of headroom keeps the scaled peak below FP16 overflow.
    constexpr unsigned Batch=T::Batch,Columns=T::Columns,TPC=T::TPC,AParts=Batch*4U/T::Threads;
    using B=typename QwenGsqCore<Storage>::WeightDecode::template Block<TPC>;
    const unsigned batch=blockIdx.y,tile=blockIdx.x;
    const auto& csr=view.csr;
    if(csr.summary[0]||batch>=csr.summary[2])return;
    const unsigned begin=csr.begins[batch],count=csr.begins[batch+1U]-begin,expert=csr.experts[batch];
    using Stage=F16Stage<Batch,Columns,T::LTune>;
    __shared__ __align__(16) Stage sb[1];
    __shared__ F16Rows<Batch> rows;
    __shared__ unsigned tables[B::table_bytes?B::table_bytes/4U:1U];
    const unsigned t=threadIdx.x;
    B::load_tables(tables,t,T::Threads);
    if(t<Batch) {
        const bool live=t<count;const unsigned r=live?csr.rows[begin+t]:0U,slot=live?csr.slots[begin+t]:0U;
        rows.row[t]=r;rows.slot[t]=slot;
        rows.exponent[t]=live?(f16_exponent(__uint_as_float(static_cast<unsigned>(at(view.down_sums,r)[slot]))) - (H32 ? 1 : 0)):0;
    }
    __syncthreads();
    const unsigned steps=width/64U;
    // A words per part and step: four FP32 uint4 (16 h values), or with DA16 two image uint4 (the same 16 values as FP16).
    constexpr unsigned AWords=DA16?2U:4U;
    using ASrc=std::conditional_t<DA16,const uint4*,const float*>;
    ASrc a_src[AParts];float a_scale[AParts];bool a_live[AParts];unsigned a_row[AParts],a_part[AParts];
#pragma unroll
    for(unsigned j=0;j<AParts;++j) {
        const unsigned c=t+T::Threads*j;
        a_row[j]=c/4U;a_part[j]=c%4U;a_live[j]=a_row[j]<count;
        a_scale[j]=ldexpf(1.0F,rows.exponent[a_row[j]]);
        if constexpr(DA16)a_src[j]=image+static_cast<std::size_t>(begin+(a_live[j]?a_row[j]:0U))*(width/8U)+2U*a_part[j];
        else a_src[j]=at(view.output,rows.row[a_row[j]])+2ULL*rows.slot[a_row[j]]*width+16U*a_part[j];
    }
    const unsigned b_col=t%Columns,b_part=t/Columns;
    constexpr unsigned BChunks=8U/TPC;
    const unsigned char* b_row=weights+(static_cast<unsigned long long>(expert)*hidden+tile*Columns+b_col)*gsq_a8::row_bytes(Storage,width);
    struct Regs { uint4 a[AParts][AWords]{}; typename B::Raw b{}; };
    struct Cvt { uint4 a[AParts][2],b[BChunks]; };
    const auto fetch=[&](unsigned step,Regs& r) {
        if constexpr((Tune&1024U)!=0U)return;
#pragma unroll
        for(unsigned j=0;j<AParts;++j)if(a_live[j])
#pragma unroll
            for(unsigned q=0;q<AWords;++q) {
                if constexpr(DA16)r.a[j][q]=f16_load(a_src[j]+8U*step+q);
                else r.a[j][q]=f16_load(a_src[j]+64U*step+4U*q);
            }
        B::fetch(b_row,step,b_part,r.b);
    };
    const auto stage=[&](unsigned step,const Regs& r,unsigned buf) {
        Stage& st=sb[buf];
        if constexpr((Tune&512U)!=0U) {
#pragma unroll
            for(unsigned j=0;j<AParts;++j){*st.a16(a_row[j],16U*a_part[j])=r.a[j][0];*st.a16(a_row[j],16U*a_part[j]+8U)=r.a[j][AWords/2U];}
#pragma unroll
            for(unsigned q=0;q<BChunks;++q)*st.b16(b_col,(64U/TPC)*b_part+8U*q)=B::raw4(r.b);
            return;
        }
        Cvt cv;
#pragma unroll
        for(unsigned j=0;j<AParts;++j) {
            if constexpr(H32) {
                float v[16];
#pragma unroll
                for(unsigned q=0;q<4U;++q) {
                    const auto words=r.a[j][q];
                    v[4U*q]=__uint_as_float(words.x); v[4U*q+1U]=__uint_as_float(words.y);
                    v[4U*q+2U]=__uint_as_float(words.z); v[4U*q+3U]=__uint_as_float(words.w);
                }
                moe_core::h32::butterfly(v,16U*(a_part[j]%2U));
                const float s=a_scale[j];
#pragma unroll
                for(unsigned q=0;q<2U;++q) {
                    const float* p=v+8U*q;
                    cv.a[j][q]={f16_pair(p[0]*s,p[1]*s),f16_pair(p[2]*s,p[3]*s),
                                f16_pair(p[4]*s,p[5]*s),f16_pair(p[6]*s,p[7]*s)};
                }
            } else if constexpr(DA16){cv.a[j][0]=r.a[j][0];cv.a[j][1]=r.a[j][1];(void)a_scale[j];}
            else {
                cv.a[j][0]=f16_from_f32(r.a[j][0],r.a[j][1],a_scale[j]);
                cv.a[j][1]=f16_from_f32(r.a[j][2],r.a[j][3],a_scale[j]);
            }
        }
        B::convert(r.b,step,b_part,tables,cv.b);
#pragma unroll
        for(unsigned j=0;j<AParts;++j){*st.a16(a_row[j],16U*a_part[j])=cv.a[j][0];*st.a16(a_row[j],16U*a_part[j]+8U)=cv.a[j][1];}
#pragma unroll
        for(unsigned q=0;q<BChunks;++q)*st.b16(b_col,(64U/TPC)*b_part+8U*q)=cv.b[q];
    };
    const unsigned lane=t&31U,wave=t/32U,i=lane&15U,h=lane>>4U,rh=wave/T::Groups,cg=wave%T::Groups;
    const unsigned rbase=64U*rh,mb=count>rbase?min(4U,(count-rbase+15U)/16U):0U;
    const unsigned cols[2]{32U*cg,32U*cg+16U};
    f32x8 acc[4][2]={};
    f16_pipeline<Tune,Regs>(steps,fetch,stage,[&](unsigned){if constexpr((Tune&256U)==0U)f16_step_rows(sb[0],rbase,mb,cols,i,acc);});
#pragma unroll
    for(unsigned mi=0;mi<4U;++mi)if(mi<mb)
#pragma unroll
    for(unsigned e=0;e<8U;++e) {
        const unsigned a=rbase+16U*mi+2U*e+h;
        if(a>=count)continue;
        const float unscale=ldexpf(1.0F,-rows.exponent[a]);
        const std::uint64_t index=static_cast<std::uint64_t>(rows.slot[a])*hidden+tile*Columns+32U*cg+i;
        if constexpr(RouteBf16) {  // one packed word per lane at the 32-column group; a depends only on the half-wave
            auto* words=reinterpret_cast<std::uint16_t*>(at(view.rawdots,rows.row[a]));
            strix::moe_route_bf16_store_pair(words,index-i,i,acc[mi][0][e]*unscale,acc[mi][1][e]*unscale);
        } else {
            float* out=at(view.rawdots,rows.row[a])+index;
            out[0]=acc[mi][0][e]*unscale;out[16]=acc[mi][1][e]*unscale;
        }
    }
}
