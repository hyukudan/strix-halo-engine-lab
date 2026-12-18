// qpf2k/moe: the body of project_quantized_prefill_f16x, included verbatim by the kernel (hip_moe_q4k_a8_known_rows.hip, identical tokens: the
// macros below expand to the original lines) and by the P1 fused launch (hip_moe_prefill_p1.inc). STRIX_F16X_BATCH_TILE
// declares batch / tile, STRIX_F16X_LDS(Stage, Rows) the stage `sb` (indexable) and the rows table `rows`.
#ifdef STRIX_F16X_TILE
    using T=STRIX_F16X_TILE;
#else
    using T=F16TileX<Tune,Core>;
#endif
    constexpr bool Panel=requires { T::RowTiles; };
    constexpr bool Code=f16_code_operand<T>;
#ifdef STRIX_F16X_PROJECT_CODE_IMAGE
    constexpr bool CodeImg=STRIX_F16X_PROJECT_CODE_IMAGE;  // the kernel's CodeImage template parameter
#else
    constexpr bool CodeImg=false;
#endif
    constexpr unsigned RowTiles=F16StageOf<T>::row_tiles;
    constexpr unsigned Batch=T::Batch,Columns=T::Columns,Outputs=Columns/2U,TPC=T::TPC,AChunks=T::AChunks;
    STRIX_F16X_BATCH_TILE
    const auto& csr=view.csr;
    if((csr.summary[0]&~projection_nonfinite)||batch>=csr.summary[2])return;
    const unsigned begin=csr.begins[batch];
    unsigned pair_end=0U; // core2 bit 6: end of the paired batch (0 = this batch alone)
    if constexpr(T::Wide||(Core&256U)!=0U) {
        // Batches of an expert are consecutive 128-assignment runs from its CSR offset: the even one of each pair runs both.
        const unsigned e=csr.experts[batch];
        const bool odd=((begin-csr.offsets[e])/128U)&1U;
        const bool paired=odd||(batch+1U<csr.summary[2]&&csr.experts[batch+1U]==e);
        if constexpr(T::Wide) {
            // Core bit 8 split: the 256-row kernel runs only the pairs (a lone batch goes to the 128-row launch).
            if(odd||((Core&256U)!=0U&&!paired))return;
            if(paired)pair_end=csr.begins[batch+2U];
        } else if(paired)return; // 128-row launch of the split: lone batches only
    }
    const unsigned count=(pair_end?pair_end:csr.begins[batch+1U])-begin,expert=csr.experts[batch];
    using Stage=typename F16StageOf<T>::type;
    STRIX_F16X_LDS(Stage,F16Rows<T::Table?Batch:1U>)
    const unsigned t=threadIdx.x;
    if constexpr(T::Table) if(t<Batch) {
        const bool live=t<count;const unsigned r=live?csr.rows[begin+t]:0U;
        rows.row[t]=r;rows.slot[t]=live?csr.slots[begin+t]:0U;rows.exponent[t]=live?at(view.sums,r)[0]:0;
    }
    const auto row_of=[&](unsigned a)->unsigned{if constexpr(T::Table)return rows.row[a];else return a<count?csr.rows[begin+a]:0U;};
    const auto slot_of=[&](unsigned a)->unsigned{if constexpr(T::Table)return rows.slot[a];else return a<count?csr.slots[begin+a]:0U;};
    const auto exp_of=[&](unsigned a)->int{if constexpr(Code)return 0;else if constexpr(T::Table)return rows.exponent[a];else return a<count?at(view.sums,row_of(a))[0]:0;};
    __syncthreads();
    constexpr unsigned block_bytes=Q5K?176U:144U,qs_at=Q5K?48U:16U,mask=0x0f0f0f0fU;
    // A: chunk c = t + Threads*j is row c/8, halves 8*(c%8)..+8 of the step (rows past the batch stay zero).
    const unsigned blocks=hidden/256U,steps=hidden/64U;
    const unsigned char* a_src[AChunks];float a_scale[AChunks];bool a_live[AChunks];unsigned a_row[AChunks],a_half[AChunks];
#pragma unroll
    for(unsigned j=0;j<AChunks;++j) {
        const unsigned c=t+T::Threads*j;
        a_row[j]=c/8U;a_half[j]=8U*(c%8U);a_live[j]=a_row[j]<count;
        const unsigned safe=Panel&&a_row[j]>=Batch?0U:a_row[j];
        a_scale[j]=ldexpf(1.0F,exp_of(safe));
        // Probe 8192 (hot A, attribution only): every row reads the batch's first row (same instructions, L0/L2 hits).
        const unsigned ar=(Tune&8192U)?0U:safe;
        a_src[j]=(Tune&16U)?reinterpret_cast<const unsigned char*>(a16+static_cast<std::size_t>(row_of(ar))*(hidden/8U))+2U*a_half[j]:
            reinterpret_cast<const unsigned char*>(at(view.input,row_of(ar)))+2U*a_half[j];
    }
    // core2 whole-plane forms (core bit 1): the A addresses stay live across the whole K loop; keep them as 32-bit offsets
    // from the wave-uniform base (one VGPR per chunk instead of a 64-bit pointer). An image or prompt holds far less than 4 GiB.
    constexpr bool a_offsets=(Core&2U)!=0U;
    const unsigned char* const a_base=(Tune&16U)?reinterpret_cast<const unsigned char*>(a16):
        reinterpret_cast<const unsigned char*>(at(view.input,0U));
    unsigned a_off[AChunks];
#pragma unroll
    for(unsigned j=0;j<AChunks;++j)a_off[j]=a_offsets?static_cast<unsigned>(a_src[j]-a_base):0U;
    // B: column t % Columns, part t / Columns: qs dwords 8/TPC*part.. of the step's pair (and the same qh dwords).
    const unsigned b_col=t%Columns,b_part=t/Columns;
    constexpr unsigned BWords=8U/TPC;
    // Probe 16384 (hot B, attribution only): every batch reads expert 0's weights.
    const unsigned b_expert=(Tune&16384U)?0U:expert;
    const unsigned char* b_src=(b_col<Outputs?gate:up)+
        (static_cast<unsigned long long>(b_expert)*outputs+tile*Outputs+(b_col%Outputs))*blocks*block_bytes;
    // BWords 2 (four threads per B column, core bit 6): one 8-byte qs (and qh) load per thread and step.
    constexpr unsigned QN=BWords>=4U?BWords/4U:1U;
    using QV=typename f16_qv<(BWords>=4U)>::type;
    struct Regs { uint4 a[AChunks]{},h{}; QV q[QN]{},qh[QN]{}; };
    struct Cvt { uint4 a[AChunks],b[BWords]; kquant_code::Affine coeff[2]; };
    // late_hdr (core2 forms whose D register stages would exceed the 8-wave budget): the superblock header (and the Q5_K
    // qh words) are read when the step is converted instead of being held in every prefetch stage (4 + 4 VGPRs per stage).
    // Attribution probes 512 / 4096 keep the stage registers.
    // The same bytes reach the same arithmetic; only when they are loaded changes.
    constexpr bool late_hdr=Core!=0U&&(Core&2U)==0U&&(Tune&(512U|4096U))==0U&&(Q5K||prefill_core2_depth(Core)+(T::Wide?1U:0U)>=4U);
#ifdef STRIX_F16X_HDR_REUSE
    // Two alternating register stages keep the same K256 header for their second use.
    constexpr bool hdr_reuse=STRIX_F16X_HDR_REUSE&&!Panel&&Core==0U&&(Tune&1U)==0U;
#else
    constexpr bool hdr_reuse=false;
#endif
    const auto fetch=[&](unsigned step,Regs& r) {
        if constexpr((Tune&1024U)!=0U)return;
        if constexpr((Tune&2048U)==0U)
#pragma unroll
        for(unsigned j=0;j<AChunks;++j) {
            // Branch-free loads (a row past the batch reads the first table row; staging writes zero for it, as the base), so
            // the wait-count pass can wait for exactly the oldest register stage (a skipped exec-masked load forces
            // vmcnt(0), which drains every younger prefetch).
            if constexpr(a_offsets)r.a[j]=f16_load(a_base+a_off[j]+128U*step);
            else if constexpr(Core!=0U)r.a[j]=f16_load(a_src[j]+128U*step);
            else if(a_live[j])r.a[j]=f16_load(a_src[j]+128U*step);
        }
        if constexpr((Tune&4096U)!=0U)return;
        const unsigned char* blk=b_src+(step/4U)*block_bytes;
        const bool hdr_load=!late_hdr&&(!hdr_reuse||step%4U<2U);
        if(hdr_load)r.h=f16_load(blk);
        if constexpr(BWords>=4U) {
#pragma unroll
        for(unsigned w=0;w<BWords/4U;++w) {
            r.q[w]=f16_load(blk+qs_at+32U*(step%4U)+4U*BWords*b_part+16U*w);
            if constexpr(Q5K)if(hdr_load)r.qh[w]=f16_load(blk+16U+4U*BWords*b_part+16U*w);
        }
        } else {
            r.q[0]=f16_load8(blk+qs_at+32U*(step%4U)+4U*BWords*b_part);
            if constexpr(Q5K)if(hdr_load)r.qh[0]=f16_load8(blk+16U+4U*BWords*b_part);
        }
    };
    bool fast_block=false;
    constexpr bool reuse_scales=[] {
        if constexpr(requires { T::ReuseDecodedScales; })
            return T::ReuseDecodedScales&&hdr_reuse&&Tune==82U&&!Code&&!Q5K;
        return false;
    }();
    [[maybe_unused]] strix::moe_core::KQuantHeaderScales header_scales;
    // direct (core2 only): each converted value is stored to that stage as soon as it is formed, so only one K pair of
    // B (and one A chunk) is live at a time instead of the whole Cvt (same values, same stage bytes before the barrier).
    const auto convert=[&](unsigned step,const Regs& r,Cvt& cv,Stage* direct=nullptr) {
#pragma unroll
        for(unsigned j=0;j<AChunks;++j) {
            cv.a[j]=Code||(Tune&16U)?r.a[j]:f16_from_bf16(r.a[j],a_scale[j]);
            if constexpr(Core!=0U)if(!a_live[j])cv.a[j]=uint4{0U,0U,0U,0U};
            if constexpr(Core!=0U)if(direct)*direct->a16(a_row[j],a_half[j])=cv.a[j];
        }
        const unsigned char* const late_blk=late_hdr?b_src+(step/4U)*block_bytes:nullptr;
        const uint4 rh=late_hdr?f16_load(late_blk):r.h;
        const unsigned p=step%4U,g0=2U*p,g1=g0+1U;
        float d,dm;
        if constexpr(reuse_scales) {
            header_scales.refresh(p,rh.x,[](std::uint16_t bits){return __half2float(__ushort_as_half(bits));});
            d=header_scales.d;
            dm=header_scales.dm;
        } else {
            d=__half2float(__ushort_as_half(static_cast<unsigned short>(rh.x&65535U)));
            dm=__half2float(__ushort_as_half(static_cast<unsigned short>(rh.x>>16U)));
        }
        const float a0=d*static_cast<float>(factor(rh,g0,false)),b0=-(dm*static_cast<float>(factor(rh,g0,true)));
        const float a1=d*static_cast<float>(factor(rh,g1,false)),b1=-(dm*static_cast<float>(factor(rh,g1,true)));
        // a = d*sc, b = -dmin*m with sc, m <= 63 and q <= 15 (Q4_K) or 31 (Q5_K): checked once per superblock (the
        // steps 4s..4s+3 convert in order and share the header).
        if constexpr(Code) {
            cv.coeff[0]=kquant_code::affine(d,dm,factor(rh,g0,false),factor(rh,g0,true));
            cv.coeff[1]=kquant_code::affine(d,dm,factor(rh,g1,false),factor(rh,g1,true));
        } else if constexpr((Tune&64U)!=0U)if(p==0U)fast_block=__all(QwenKDecode::f16_affine_exact(rh.x&65535U,63U*(Q5K?31U:15U),rh.x>>16U,63U));
        const bool fast=(Tune&64U)!=0U&&fast_block;
        unsigned q[BWords],qh[BWords];
        if constexpr(BWords>=4U) {
#pragma unroll
        for(unsigned w=0;w<BWords/4U;++w) {
            q[4U*w]=r.q[w].x;q[4U*w+1U]=r.q[w].y;q[4U*w+2U]=r.q[w].z;q[4U*w+3U]=r.q[w].w;
            QV rqh=r.qh[w];
            if constexpr(late_hdr&&Q5K)rqh=f16_load(late_blk+16U+4U*BWords*b_part+16U*w);
            qh[4U*w]=rqh.x;qh[4U*w+1U]=rqh.y;qh[4U*w+2U]=rqh.z;qh[4U*w+3U]=rqh.w;
        }
        } else {
            QV rqh=r.qh[0];
            if constexpr(late_hdr&&Q5K)rqh=f16_load8(late_blk+16U+4U*BWords*b_part);
            q[0]=r.q[0].x;q[1]=r.q[0].y;qh[0]=rqh.x;qh[1]=rqh.y;
        }
#pragma unroll
        for(unsigned k=0;k<BWords;k+=2U) {
            unsigned l0=q[k]&mask,u0=(q[k]>>4U)&mask,l1=q[k+1U]&mask,u1=(q[k+1U]>>4U)&mask;
            if constexpr(Q5K) {
                l0|=((qh[k]>>g0)&0x01010101U)<<4U;u0|=((qh[k]>>g1)&0x01010101U)<<4U;
                l1|=((qh[k+1U]>>g0)&0x01010101U)<<4U;u1|=((qh[k+1U]>>g1)&0x01010101U)<<4U;
            }
            if constexpr(Code) {
                const auto x0=bf16_code_bytes(l0),x1=bf16_code_bytes(l1);
                const auto y0=bf16_code_bytes(u0),y1=bf16_code_bytes(u1);
                cv.b[k]={x0.x,x0.y,x1.x,x1.y};cv.b[k+1U]={y0.x,y0.y,y1.x,y1.y};
            } else if(fast) {
                const uint2 x0=QwenKDecode::f16_affine_u8_fast(l0,a0*16777216.0F,b0),x1=QwenKDecode::f16_affine_u8_fast(l1,a0*16777216.0F,b0);
                const uint2 y0=QwenKDecode::f16_affine_u8_fast(u0,a1*16777216.0F,b1),y1=QwenKDecode::f16_affine_u8_fast(u1,a1*16777216.0F,b1);
                cv.b[k]={x0.x,x0.y,x1.x,x1.y};cv.b[k+1U]={y0.x,y0.y,y1.x,y1.y};
            } else {
                const uint2 x0=QwenKScalarDecode::f16_affine_u8(l0,a0,b0),x1=QwenKScalarDecode::f16_affine_u8(l1,a0,b0),y0=QwenKScalarDecode::f16_affine_u8(u0,a1,b1),y1=QwenKScalarDecode::f16_affine_u8(u1,a1,b1);
                cv.b[k]={x0.x,x0.y,x1.x,x1.y};cv.b[k+1U]={y0.x,y0.y,y1.x,y1.y};
            }
            if constexpr(Core!=0U)if(direct) {
                const unsigned kq=BWords*b_part+k;
                *direct->b16(b_col,4U*kq)=cv.b[k];*direct->b16(b_col,32U+4U*kq)=cv.b[k+1U];
            }
        }
    };
    const auto store=[&](const Cvt& cv,Stage& st) {
#pragma unroll
        for(unsigned j=0;j<AChunks;++j)*st.a16(a_row[j],a_half[j])=cv.a[j];
#pragma unroll
        for(unsigned k=0;k<BWords;k+=2U) {
            const unsigned kq=BWords*b_part+k;
            *st.b16(b_col,4U*kq)=cv.b[k];*st.b16(b_col,32U+4U*kq)=cv.b[k+1U];
        }
    };
    const auto stage=[&](unsigned step,const Regs& r,unsigned buf) {
        Stage& st=sb[buf];
        if constexpr((Tune&512U)!=0U) {
#pragma unroll
            for(unsigned j=0;j<AChunks;++j)*st.a16(a_row[j],a_half[j])=r.a[j];
if constexpr(BWords>=4U)
#pragma unroll
            for(unsigned w=0;w<BWords/4U;++w){*st.b16(b_col,BWords*4U*b_part+8U*w)=r.q[w];*st.b16(b_col,32U+BWords*4U*b_part+8U*w)=r.h;}
            return;
        }
        Cvt cv;
        if constexpr(Core!=0U) {convert(step,r,cv,&st);return;}
        convert(step,r,cv);
        store(cv,st);
    };
    const unsigned lane=t&31U,wave=Core?static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(t/32U))):t/32U,i=lane&15U,h=lane>>4U,rh=wave/T::Groups,cg=wave%T::Groups;
    const unsigned rbase=16U*RowTiles*rh,mb=count>rbase?min(RowTiles,(count-rbase+15U)/16U):0U;
    const unsigned cols[2]{16U*cg,Outputs+16U*cg};
    f32x8 acc[RowTiles][2]={};
    if constexpr(Panel) {
        f16_panel_pipeline<false,Regs>(steps,fetch,[&](unsigned step,const Regs& r) {
            Cvt cv;
            convert(step,r,cv);
            f16_consume_panel(sb[0],rbase,mb,cols,i,acc,[&]<unsigned Half>() {
#pragma unroll
                for(unsigned j=0;j<AChunks;++j)
                    if(a_row[j]<Batch&&a_half[j]/32U==Half)*sb[0].a16(a_row[j],a_half[j]%32U)=cv.a[j];
#pragma unroll
                for(unsigned k=0;k<BWords;k+=2U)
                    *sb[0].b16(b_col,4U*(BWords*b_part+k))=cv.b[k+Half];
                if constexpr(Code) if(b_part==0U) {
                    sb[0].scale[b_col]=cv.coeff[Half].scale;
                    sb[0].second[b_col]=cv.coeff[Half].bias;
                }
            });
        });
    } else if constexpr((Core&128U)!=0U) {
        const unsigned smb=static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(mb)));
        f16_pipeline_d<prefill_core2_depth(Core),Regs>(steps,fetch,stage,[&](unsigned){f16_step_rows_s<Core>(sb[0],rbase,smb,cols,i,acc);});
    } else if constexpr(Core!=0U)
        f16_by_mb(mb,[&]<unsigned MB>(){f16_pipeline_d<prefill_core2_depth(Core),Regs>(steps,fetch,stage,[&](unsigned){f16_step_rows_u<MB,Core>(sb[0],rbase,cols,i,acc);});});
    else f16_pipeline<Tune,Regs>(steps,fetch,stage,[&](unsigned){if constexpr((Tune&256U)==0U)f16_step_rows(sb[0],rbase,mb,cols,i,acc);});
    const unsigned out=tile*Outputs+16U*cg+i;
#ifdef STRIX_F16X_PROJECT_COMPACT_ACTIVATION
    constexpr bool Compact=STRIX_F16X_PROJECT_COMPACT_ACTIVATION;
#else
    constexpr bool Compact=false;
#endif
#ifdef STRIX_F16X_PROJECT_H_FP16
    constexpr bool H16=STRIX_F16X_PROJECT_H_FP16; // FAST: FP16 h with a tile exponent (moe_core/swiglu_h_tiles.hpp)
#else
    constexpr bool H16=false;
#endif
    // max |h| of each (row, slot): the T::Groups waves of a row band own disjoint columns of the same rows. Each group's
    // lane 0 stores its word into an LDS table placed on the K loop's stage (dead once every wave has left the loop), and
    // one thread per row publishes the CTA's word with a single global atomicMax: T::Groups times fewer global atomics,
    // the same final word (unsigned max, moe_core/swiglu_h_tiles.hpp). A stage too small for the table keeps the
    // per-group atomics.
    using HMax=strix::moe_core::swiglu_h::MaxPartials<T::Groups,Batch>;
    constexpr bool LdsMax=H16&&!Compact&&!CodeImg&&sizeof(Stage)>=HMax::bytes+4U*Batch;
    static_assert(!H16||(LdsMax&&!Code&&!Panel),"FP16 h: plain f16x tiles with the LDS max table");
    const bool publish_max=!Compact&&!CodeImg&&(!Code||!view.code_activation_bf16); // CTA-uniform (kernel argument)
    [[maybe_unused]] std::uint32_t* const hmax=reinterpret_cast<std::uint32_t*>(&sb[0]);
    if constexpr(LdsMax)if(publish_max)__syncthreads();
    [[maybe_unused]] std::conditional_t<H16, float[RowTiles][8], int> hkeep{};
#pragma unroll
    for(unsigned mi=0;mi<RowTiles;++mi)if(mi<mb)
#pragma unroll
    for(unsigned e=0;e<8U;++e) {
        const unsigned a=rbase+16U*mi+2U*e+h;
        const bool live=a<count;
        const unsigned r=row_of(live?a:0U),slot=slot_of(live?a:0U);
        const float unscale=ldexpf(1.0F,-exp_of(live?a:0U));
        const float g=acc[mi][0][e]*unscale,u=acc[mi][1][e]*unscale;
#ifdef STRIX_F16X_SWIGLU_LIMIT
        // Clamp trait (project_quantized_prefill_f16x_clamped, strix::moe::swiglu_clamp): the product of the clamped projections; `bad`
        // below stays on the raw g / u (fail closed, as the C1 trait).
        const auto clamped=strix::moe::swiglu_clamp(g,u,STRIX_F16X_SWIGLU_LIMIT);
        const float hv=(clamped.gate/(1.0F+expf(-clamped.gate)))*clamped.up;
#else
        const float hv=(g/(1.0F+expf(-g)))*u;
#endif
        bool bad=!isfinite(g)||!isfinite(u)||!isfinite(hv);
        if(live) {
            if constexpr(Compact) {
                const auto word=static_cast<std::uint16_t>(bf16_word(hv));
                reinterpret_cast<std::uint16_t*>(at(view.output,r))[slot*outputs+out]=word;
                bad=bad||(word&0x7f80U)==0x7f80U; // A finite FP32 value can round to BF16 infinity.
            } else if constexpr(H16) {
                hkeep[mi][e]=hv; // stored once the tile exponent of its (row, slot) is known
            } else {
#ifdef STRIX_F16X_PROJECT_CODE_IMAGE
                // Each tile owns disjoint columns. Down runs after the whole gate/up launch on the same stream.
                if constexpr(CodeImg)
                    reinterpret_cast<std::uint16_t*>(const_cast<uint4*>(a16))[static_cast<std::size_t>(begin+a)*outputs+out]=
                        static_cast<std::uint16_t>(bf16_word(hv));
                else
#endif
                if(Code && view.code_activation_bf16)
                    reinterpret_cast<std::uint16_t*>(at(view.output,r))[slot*outputs+out]=static_cast<std::uint16_t>(bf16_word(hv));
                else if constexpr((Core&4U)!=0U)f16_store_global(at(view.output,r)+slot*2U*outputs+out,hv);
                else at(view.output,r)[slot*2U*outputs+out]=hv;
            }
        }
        if (publish_max) {
            float m=fabsf(hv);
            for(int stride=8;stride!=0;stride/=2)m=fmaxf(m,strix::hip_wave32_dpp::xor32(m, stride));
            if constexpr(LdsMax) {
                if(live&&i==0U)hmax[HMax::index(cg,a)]=__float_as_uint(m);
            } else if(live&&i==0U)atomicMax(reinterpret_cast<unsigned*>(at(view.down_sums,r))+slot,__float_as_uint(m));
        }
#ifdef STRIX_F16X_PROJECT_COMPACT_MAX
        // Packed BF16 h with the FP16 product down (moe-kquant-bf16-activation-da16-v2): the slot maximum the down's
        // scale reads is the maximum of the stored values, i.e. of BF16(h) (rounding is monotonic, so it is BF16(max |h|)).
        if constexpr(Compact&&STRIX_F16X_PROJECT_COMPACT_MAX) {
            float m=fabsf(__uint_as_float(bf16_word(hv)<<16U));
            for(int stride=8;stride!=0;stride/=2)m=fmaxf(m,strix::hip_wave32_dpp::xor32(m, stride));
            if(live&&i==0U)atomicMax(reinterpret_cast<unsigned*>(at(view.down_sums,r))+slot,__float_as_uint(m));
        }
#endif
        if(live&&bad){atomicOr(at(view.status,r),projection_nonfinite);atomicOr(csr.summary,projection_nonfinite);}
    }
    if constexpr(LdsMax)if(publish_max) {
        __syncthreads();
        // Every live row has a word from each of its T::Groups waves (they share the row band and its mb).
        [[maybe_unused]] int* const hexp=reinterpret_cast<int*>(hmax+HMax::words);
        for(unsigned a=t;a<count;a+=T::Threads) {
            const unsigned r=row_of(a),slot=slot_of(a);
            const std::uint32_t word=HMax::reduce(hmax,a);
            atomicMax(reinterpret_cast<unsigned*>(at(view.down_sums,r))+slot,word);
            if constexpr(H16) {
                const int e=strix::moe_core::swiglu_h::f16_scale_exponent(word);
                hexp[a]=e;
                reinterpret_cast<int*>(at(view.output,r)+slot*2U*outputs)[strix::moe_core::swiglu_h::h16_exponent_word(outputs,tile)]=e;
            }
        }
        if constexpr(H16) {
            __syncthreads();
#pragma unroll
            for(unsigned mi=0;mi<RowTiles;++mi)if(mi<mb)
#pragma unroll
            for(unsigned e=0;e<8U;++e) {
                const unsigned a=rbase+16U*mi+2U*e+h;
                if(a<count) {
                    const _Float16 x=static_cast<_Float16>(hkeep[mi][e]*strix::moe_core::swiglu_h::pow2(hexp[a]));
                    reinterpret_cast<std::uint16_t*>(at(view.output,row_of(a))+slot_of(a)*2U*outputs)[out]=
                        __builtin_bit_cast(unsigned short,x);
                }
            }
        }
    }
