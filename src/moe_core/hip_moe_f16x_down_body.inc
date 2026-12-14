// qpf2k/moe: the body of down_prefill_f16x, included verbatim by the kernel (hip_moe_q4k_a8_known_rows.hip, identical tokens: the
// macros below expand to the original lines) and by the P1 fused launch (hip_moe_prefill_p1.inc). STRIX_F16X_BATCH_TILE
// declares batch / tile, STRIX_F16X_LDS(Stage, Rows) the stage `sb` (indexable) and the rows table `rows`,
// STRIX_F16X_DOWN_GUARD the early return (P1 decides it once per CTA from an atomic read before the body: empty there).
#ifdef STRIX_F16X_TILE
    using T=STRIX_F16X_TILE;
#else
    using T=F16Tile<Tune>;
#endif
    [[maybe_unused]] constexpr bool Panel=requires { T::RowTiles; };
    constexpr bool Code=f16_code_operand<T>;
#ifdef STRIX_F16X_DOWN_COMPACT_ACTIVATION
    constexpr bool CompactInput=STRIX_F16X_DOWN_COMPACT_ACTIVATION;
#else
    constexpr bool CompactInput=false;
#endif
    const bool compact_input=CompactInput||(Code&&view.code_activation_bf16);
    constexpr unsigned RowTiles=F16StageOf<T>::row_tiles;
    constexpr unsigned Batch=T::Batch,Columns=T::Columns,TPC=T::TPC,AParts=(Batch*4U+(Panel?T::Threads-1U:0U))/T::Threads;
    STRIX_F16X_BATCH_TILE
    const auto& csr=view.csr;
    STRIX_F16X_DOWN_GUARD
    // DA16 uses the panel's native 16-bit operand (FP16 or BF16), laid out in CSR order.
#ifdef STRIX_F16X_DOWN_A16
    constexpr bool AImage=STRIX_F16X_DOWN_A16;
    [[maybe_unused]] const uint4* a_img[AParts]{};
#else
    constexpr bool AImage=false;
#endif
    const unsigned begin=csr.begins[batch],count=csr.begins[batch+1U]-begin,expert=csr.experts[batch];
    using Stage=typename F16StageOf<T>::type;
    STRIX_F16X_LDS(Stage,F16Rows<T::Table?Batch:1U>)
    const unsigned t=threadIdx.x;
    if constexpr(T::Table) if(t<Batch) {
        const bool live=t<count;const unsigned r=live?csr.rows[begin+t]:0U,slot=live?csr.slots[begin+t]:0U;
        rows.row[t]=r;rows.slot[t]=slot;
        if constexpr(!(Code&&AImage)) {
            if (compact_input) rows.exponent[t]=0;
            else rows.exponent[t]=live?f16_exponent(__uint_as_float(static_cast<unsigned>(at(view.down_sums,r)[slot]))):0;
        }
    }
    const auto row_of=[&](unsigned a)->unsigned{if constexpr(T::Table)return rows.row[a];else return a<count?csr.rows[begin+a]:0U;};
    const auto slot_of=[&](unsigned a)->unsigned{if constexpr(T::Table)return rows.slot[a];else return a<count?csr.slots[begin+a]:0U;};
    const auto exp_of=[&](unsigned a)->int{if constexpr(Code)return 0;else if constexpr(T::Table)return rows.exponent[a];else return a<count?f16_exponent(__uint_as_float(static_cast<unsigned>(at(view.down_sums,row_of(a))[slot_of(a)]))):0;};
    __syncthreads();
#ifdef STRIX_F16X_DOWN_KQ
    // K-quant down trait (down_prefill_f16x_kq, `KQ` = F16xKQuantDown<Type>): rows of width/256 superblocks; the B lines below
    // are the trait's, everything else is this body.
    const unsigned steps=width/64U;
#else
    constexpr unsigned block_bytes=Q51?24U:34U;
    const unsigned groups=width/32U,steps=width/64U;
#endif
    // A: part c = t + Threads*j is row c/4, K values 16*(c%4).. of the step (FP32 h, scaled and rounded here).
    [[maybe_unused]] constexpr unsigned AWords=(AImage||CompactInput)?2U:4U;
    const unsigned char* a_src[AParts];float a_scale[AParts];bool a_live[AParts];unsigned a_row[AParts],a_part[AParts];
#pragma unroll
    for(unsigned j=0;j<AParts;++j) {
        const unsigned c=t+T::Threads*j;
        a_row[j]=c/4U;a_part[j]=c%4U;a_live[j]=a_row[j]<count;
#ifdef STRIX_F16X_DOWN_A16
        if constexpr(AImage) {
            a_img[j]=image+static_cast<std::size_t>(begin+(a_live[j]?a_row[j]:0U))*(width/8U)+2U*a_part[j];
        } else
#endif
        {
            const unsigned safe=Panel&&a_row[j]>=Batch?0U:a_row[j];
            a_scale[j]=ldexpf(1.0F,exp_of(safe));
            // Probe 8192 (hot A, attribution only): every row reads the batch's first (row, slot).
            const unsigned ar=(Tune&8192U)?0U:safe;
            const unsigned slot = slot_of(ar);
            const auto* row = at(view.output,row_of(ar));
            if (compact_input)
                a_src[j]=reinterpret_cast<const unsigned char*>(row)+2ULL*(slot*width+16U*a_part[j]);
            else a_src[j]=reinterpret_cast<const unsigned char*>(row+2ULL*slot*width+16U*a_part[j]);
        }
    }
    // B: column t % Columns decodes K blocks 2*step + part (TPC 2) or both blocks of the step (TPC 1).
    const unsigned b_col=t%Columns,b_part=t/Columns;
    constexpr unsigned BBlocks=2U/TPC;
    const unsigned b_expert=(Tune&16384U)?0U:expert; // probe 16384 (hot B): expert 0's weights
#ifdef STRIX_F16X_DOWN_KQ
    const auto* b_src=weights+(static_cast<unsigned long long>(b_expert)*hidden+tile*Columns+b_col)*(width/256U)*KQ::block_bytes;
    struct Regs { uint4 a[AParts][AWords]{}; typename F16xKQuantRegs<KQ,BBlocks>::type b; };
    // Pair traits (KQ::pair): the even step's register stage (Regs) holds the B bytes of the step pair and the odd one
    // (Regs1) only A; the odd step's FP16 B words wait in `held` from the even stage to the odd one.
    struct RegsA { uint4 a[AParts][AWords]{}; };
    using Regs1=std::conditional_t<KQ::pair,RegsA,Regs>;
    static_assert((Tune&1U)==0U,"K-quant reads keep step s-2's bytes in the register stage: they need the two register stages");
    [[maybe_unused]] uint4 held[BBlocks][4];
    [[maybe_unused]] kquant_code::Affine held_coeff[BBlocks];
#define STRIX_F16X_DOWN_REGS auto
#else
#define STRIX_F16X_DOWN_REGS Regs
    const auto* b_src=weights+(static_cast<unsigned long long>(b_expert)*hidden+tile*Columns+b_col)*groups*block_bytes;
    struct Regs { uint4 a[AParts][4]{}; DownBlock<Q51> b[BBlocks]; };
#endif
    struct Cvt { uint4 a[AParts][2],b[BBlocks][4]; kquant_code::Affine coeff[BBlocks]; };
    const auto fetch=[&](unsigned step,STRIX_F16X_DOWN_REGS& r) {
        if constexpr((Tune&1024U)!=0U)return;
#ifdef STRIX_F16X_DOWN_A16
        if constexpr(AImage) {
#pragma unroll
            for(unsigned j=0;j<AParts;++j)strix::moe_core::GroupedF16ActivationIssue<false>::issue(a_live[j],a_img[j]+8U*step,r.a[j]);
        } else
#endif
        if constexpr((Tune&2048U)==0U)
#pragma unroll
        for(unsigned j=0;j<AParts;++j) {
            if constexpr(Core!=0U) {
#pragma unroll
                for(unsigned q=0;q<4U;++q)r.a[j][q]=f16_load(a_src[j]+256U*step+16U*q);
            } else if(a_live[j]) {
                // BF16 code activations: words 0-1 of a 128-byte step; FP16: words 0-3 of a 256-byte step. Words 0-1
                // load in one place: two branches ending in stores to words 1 and 3 were merged into one store through
                // a branch-selected pointer, which kept the register stage in scratch (144 B per lane, code panel).
                const unsigned char* const p=a_src[j]+(compact_input?128U:256U)*step;
                r.a[j][0]=f16_load(p);
                r.a[j][1]=f16_load(p+16U);
                if constexpr(!CompactInput) if(!compact_input) {
                    r.a[j][2]=f16_load(p+32U);
                    r.a[j][3]=f16_load(p+48U);
                }
            }
        }
#ifdef STRIX_F16X_DOWN_KQ
        if constexpr((Tune&4096U)==0U) {
            if constexpr(KQ::pair) {
                if constexpr(std::is_same_v<std::remove_cvref_t<decltype(r)>,Regs>)
                    r.b=KQ::template load_pair<BBlocks>(b_src,step,BBlocks*b_part);
            } else
#pragma unroll
            for(unsigned k=0;k<BBlocks;++k)KQ::template load<Panel>(r.b[k],b_src,step,BBlocks*b_part+k);
        }
#else
        if constexpr((Tune&4096U)==0U)
#pragma unroll
        for(unsigned k=0;k<BBlocks;++k)r.b[k]=down_block<Q51>(b_src,2U*step+BBlocks*b_part+k);
#endif
    };
    const auto convert=[&](unsigned step,const STRIX_F16X_DOWN_REGS& r,Cvt& cv) {
#pragma unroll
        for(unsigned j=0;j<AParts;++j) {
#ifdef STRIX_F16X_DOWN_A16
            if constexpr(AImage){cv.a[j][0]=r.a[j][0];cv.a[j][1]=r.a[j][1];}
            else
#endif
            {
            if constexpr(CompactInput) {
                cv.a[j][0]=r.a[j][0];
                cv.a[j][1]=r.a[j][1];
            } else if constexpr(Code) {
                if (view.code_activation_bf16) {
                    cv.a[j][0]=r.a[j][0];
                    cv.a[j][1]=r.a[j][1];
                } else {
                    cv.a[j][0]=bf16_from_f32(r.a[j][0],r.a[j][1]);
                    cv.a[j][1]=bf16_from_f32(r.a[j][2],r.a[j][3]);
                }
            } else {
                cv.a[j][0]=f16_from_f32(r.a[j][0],r.a[j][1],a_scale[j]);
                cv.a[j][1]=f16_from_f32(r.a[j][2],r.a[j][3],a_scale[j]);
            }
            }
            if constexpr(Core!=0U)if(!a_live[j]){cv.a[j][0]=uint4{0U,0U,0U,0U};cv.a[j][1]=uint4{0U,0U,0U,0U};}
        }
#ifdef STRIX_F16X_DOWN_KQ
        if constexpr(KQ::pair) {  // even stage: both steps' words (the odd ones to held); odd stage: the held words
            if constexpr(std::is_same_v<std::remove_cvref_t<decltype(r)>,Regs>)
                KQ::template decode_pair<Tune,BBlocks,Code>(r.b,BBlocks*b_part,cv.b,held,cv.coeff,held_coeff);
            else {
#pragma unroll
                for(unsigned k=0;k<BBlocks;++k) {
                    if constexpr(Code) cv.coeff[k]=held_coeff[k];
#pragma unroll
                    for(unsigned q=0;q<4U;++q)cv.b[k][q]=held[k][q];
                }
            }
        } else
#endif
#pragma unroll
        for(unsigned k=0;k<BBlocks;++k) {
            const unsigned half=BBlocks*b_part+k;
#ifdef STRIX_F16X_DOWN_KQ
            KQ::template decode<Tune,Code>(r.b[k],step,half,cv.b[k],&cv.coeff[k]);
#else
            if constexpr(Q51) {
                wmma_v4i b0,b1;float d,m;
                down_operands<true>(r.b[k],2U*step+half,b0,b1,d,m);
                const unsigned c[8]{static_cast<unsigned>(b0.x),static_cast<unsigned>(b0.y),static_cast<unsigned>(b0.z),static_cast<unsigned>(b0.w),
                    static_cast<unsigned>(b1.x),static_cast<unsigned>(b1.y),static_cast<unsigned>(b1.z),static_cast<unsigned>(b1.w)};
                // Q5_1: d*q + m, q <= 31.
                if((Tune&64U)!=0U&&__all(QwenKDecode::f16_q51_exact(r.b[k].head.x))) {
#pragma unroll
                    for(unsigned q=0;q<8U;q+=2U) {
                        const uint2 x=QwenKDecode::f16_affine_u8_fast(c[q],d*16777216.0F,m),y=QwenKDecode::f16_affine_u8_fast(c[q+1U],d*16777216.0F,m);
                        cv.b[k][q/2U]={x.x,x.y,y.x,y.y};
                    }
                } else {
#pragma unroll
                    for(unsigned q=0;q<8U;q+=2U) {
                        const uint2 x=QwenKScalarDecode::f16_affine_u8(c[q],d,m),y=QwenKScalarDecode::f16_affine_u8(c[q+1U],d,m);
                        cv.b[k][q/2U]={x.x,x.y,y.x,y.y};
                    }
                }
            } else f16_q80_block(r.b[k],2U*step+half,cv.b[k]);
#endif
        }
    };
    const auto store=[&](const Cvt& cv,Stage& st) {
#pragma unroll
        for(unsigned j=0;j<AParts;++j){*st.a16(a_row[j],16U*a_part[j])=cv.a[j][0];*st.a16(a_row[j],16U*a_part[j]+8U)=cv.a[j][1];}
#pragma unroll
        for(unsigned k=0;k<BBlocks;++k)
#pragma unroll
            for(unsigned q=0;q<4U;++q)*st.b16(b_col,8U*(4U*(BBlocks*b_part+k)+q))=cv.b[k][q];
    };
    const auto stage=[&](unsigned step,const STRIX_F16X_DOWN_REGS& r,unsigned buf) {
        Stage& st=sb[buf];
        if constexpr((Tune&512U)!=0U) {
#pragma unroll
            for(unsigned j=0;j<AParts;++j){*st.a16(a_row[j],16U*a_part[j])=r.a[j][0];*st.a16(a_row[j],16U*a_part[j]+8U)=r.a[j][2];}
#pragma unroll
            for(unsigned k=0;k<BBlocks;++k)for(unsigned q=0;q<4U;++q) {
#ifdef STRIX_F16X_DOWN_KQ
                uint4 w{};  // probe: raw B bytes staged (pair traits: the even stage's first bytes, the odd stage zeros)
                if constexpr(!KQ::pair)__builtin_memcpy(&w,&r.b[k],sizeof(w)<sizeof(r.b[k])?sizeof(w):sizeof(r.b[k]));
                else if constexpr(std::is_same_v<std::remove_cvref_t<decltype(r)>,Regs>)__builtin_memcpy(&w,&r.b,sizeof(w));
#else
                uint4 w;__builtin_memcpy(&w,&r.b[k],sizeof(w)<sizeof(r.b[k])?sizeof(w):sizeof(r.b[k]));
#endif
                *st.b16(b_col,8U*(4U*(BBlocks*b_part+k)+q))=w;
            }
            return;
        }
        Cvt cv;
        convert(step,r,cv);
        store(cv,st);
    };
    const unsigned lane=t&31U,wave=Core?static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(t/32U))):t/32U,i=lane&15U,h=lane>>4U,rh=wave/T::Groups,cg=wave%T::Groups;
    const unsigned rbase=16U*RowTiles*rh,mb=count>rbase?min(RowTiles,(count-rbase+15U)/16U):0U;
    const unsigned cols[2]{32U*cg,32U*cg+16U};
    f32x8 acc[RowTiles][2]={};
#ifdef STRIX_F16X_DOWN_KQ
    if constexpr(Panel) {
        f16_panel_pipeline<KQ::pair,Regs,Regs1>(steps,fetch,[&](unsigned step,const auto& r) {
            Cvt cv;
            convert(step,r,cv);
            f16_consume_panel(sb[0],rbase,mb,cols,i,acc,[&]<unsigned Half>() {
#pragma unroll
                for(unsigned j=0;j<AParts;++j)if(a_row[j]<Batch&&a_part[j]/2U==Half) {
                    const unsigned col=16U*(a_part[j]%2U);
                    *sb[0].a16(a_row[j],col)=cv.a[j][0];
                    *sb[0].a16(a_row[j],col+8U)=cv.a[j][1];
                }
#pragma unroll
                for(unsigned q=0;q<4U;++q)if(b_part==Half)*sb[0].b16(b_col,8U*q)=cv.b[0][q];
                if constexpr(Code) if(b_part==Half) {
                    sb[0].scale[b_col]=cv.coeff[0].scale;
                    sb[0].second[b_col]=cv.coeff[0].bias;
                }
            });
        });
    } else
#endif
    if constexpr((Core&128U)!=0U) {
        const unsigned smb=static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(mb)));
        f16_pipeline_d<prefill_core2_depth(Core),Regs>(steps,fetch,stage,[&](unsigned){f16_step_rows_s<Core>(sb[0],rbase,smb,cols,i,acc);});
    } else if constexpr(Core!=0U)
        f16_by_mb(mb,[&]<unsigned MB>(){f16_pipeline_d<prefill_core2_depth(Core),Regs>(steps,fetch,stage,[&](unsigned){f16_step_rows_u<MB,Core>(sb[0],rbase,cols,i,acc);});});
#ifdef STRIX_F16X_DOWN_KQ
    else f16_pipeline<Tune,Regs,Regs1>(steps,fetch,stage,[&](unsigned){if constexpr((Tune&256U)==0U)f16_step_rows(sb[0],rbase,mb,cols,i,acc);});
#else
    else f16_pipeline<Tune,Regs>(steps,fetch,stage,[&](unsigned){if constexpr((Tune&256U)==0U)f16_step_rows(sb[0],rbase,mb,cols,i,acc);});
#endif
#undef STRIX_F16X_DOWN_REGS
#pragma unroll
    for(unsigned mi=0;mi<RowTiles;++mi)if(mi<mb)
#pragma unroll
    for(unsigned e=0;e<8U;++e) {
        const unsigned a=rbase+16U*mi+2U*e+h;
        if(a>=count)continue;
        const float unscale=ldexpf(1.0F,-exp_of(a));
#ifdef STRIX_F16X_DOWN_COMPACT
        if constexpr(STRIX_F16X_DOWN_COMPACT) {
            // One packed word per lane (moe_route_bf16_store_pair): a depends only on the half-wave, so lane i ^ 1 is here.
            auto* const dots=reinterpret_cast<std::uint16_t*>(at(view.rawdots,row_of(a)));
            const auto group=std::uint64_t{slot_of(a)}*hidden+tile*Columns+32U*cg;
            ::strix::moe_route_bf16_store_pair(dots,group,i,acc[mi][0][e]*unscale,acc[mi][1][e]*unscale);
            continue;
        }
#endif
        float* out=at(view.rawdots,row_of(a))+slot_of(a)*hidden+tile*Columns+32U*cg+i;
        if constexpr((Tune&32768U)!=0U) { // probe: raw-dot stores skipped (data-dependent, never taken in practice)
            if(__float_as_uint(acc[mi][0][e])==0x7fc12345U)out[0]=acc[mi][0][e]*unscale;
            if(__float_as_uint(acc[mi][1][e])==0x7fc12345U)out[16]=acc[mi][1][e]*unscale;
        } else if constexpr((Core&4U)!=0U){f16_store_global(out,acc[mi][0][e]*unscale);f16_store_global(out+16,acc[mi][1][e]*unscale);}
#ifdef STRIX_F16X_DOWN_ROUND
        else if constexpr(STRIX_F16X_DOWN_ROUND) { // the BF16 Linear store (PrefillRows::rawdots_bf16): one rounding of the same value
            out[0]=::strix::ops::glu::epilogue<::strix::ops::glu::Round::bf16>(acc[mi][0][e]*unscale,nullptr,0U);
            out[16]=::strix::ops::glu::epilogue<::strix::ops::glu::Round::bf16>(acc[mi][1][e]*unscale,nullptr,0U);
        }
#endif
        else {out[0]=acc[mi][0][e]*unscale;out[16]=acc[mi][1][e]*unscale;}
    }
    if constexpr((Core&512U)!=0U)fuse_merge_tail<Batch,Columns,T::Threads>(fuse,view,count,tile,hidden,row_of);
    else (void)fuse;
