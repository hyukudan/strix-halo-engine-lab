// DA16 image writer: the tail every DA16 gate/up kernel runs after its own epilogue (the K-quant f16x entries in
// hip_moe_prefill_da16.inc and the GSQ f16g trait in hip_moe_gsq_f16_prefill.inc). Included by
// hip_moe_q4k_a8_known_rows.hip inside its anonymous namespace, before both users.
//
// The CTA counts its arrival on the batch's counter (release/acquire at agent scope); the LAST arriving tile of the batch
// converts the batch's h (FP32, every tile's columns) once into the FP16 image in CSR order:
// image[(begin + a) * (outputs / 8) + c] = f16_from_f32 of h words 8c..8c+7 of assignment a, scaled by
// ldexpf(1, f16_exponent(final max |h| of the (row, slot))): the same words, scale and rounding the down would apply while
// staging A, so the down's LDS operands are the same halves. A guard-skipped batch (route/prologue failure, batch >= count)
// neither counts nor converts. Rows: the caller's batch table (rows.row / rows.slot written before its K loop, never
// overwritten); Batch: its capacity (count <= Batch <= blockDim.x). last / scale_of: the caller's LDS words (its own
// variables, or its K-loop stage, dead once the epilogue has run: every use below follows a barrier of this CTA).
// TileOutputs != 0 (FAST, STRIX_QPF2K_MOE_H_FP16): the (row, slot) holds FP16 h of each gate/up tile of TileOutputs
// columns scaled by 2^e_t, then the tile exponents (moe_core/swiglu_h_tiles.hpp). Each word is restored exactly to FP32
// (h16 * 2^-e_t) and converted by the same f16_from_f32 with the same row scale: one more FP16 rounding, which changes
// the word only below the FP16 normal range.
__device__ __forceinline__ uint4 da16_h16_as_f32(unsigned w,float restore) {
    const float lo=__half2float(__ushort_as_half(static_cast<unsigned short>(w&65535U)))*restore;
    const float hi=__half2float(__ushort_as_half(static_cast<unsigned short>(w>>16U)))*restore;
    return {__float_as_uint(lo),__float_as_uint(hi),0U,0U};
}
template<unsigned TileOutputs>
__device__ __forceinline__ uint4 da16_h16_image_word(const PrefillRows& view,unsigned row,unsigned slot,unsigned outputs,unsigned c,
    float scale) {
    static_assert(TileOutputs%8U==0U,"eight h words never straddle two tiles");
    const float* const h=at(view.output,row)+2ULL*slot*outputs;
    const uint4 w=*reinterpret_cast<const uint4*>(reinterpret_cast<const std::uint16_t*>(h)+8U*c);
    const float restore=strix::moe_core::swiglu_h::pow2(
        -reinterpret_cast<const int*>(h)[strix::moe_core::swiglu_h::h16_exponent_word(outputs,8U*c/TileOutputs)]);
    const uint4 x=da16_h16_as_f32(w.x,restore),y=da16_h16_as_f32(w.y,restore),z=da16_h16_as_f32(w.z,restore),v=da16_h16_as_f32(w.w,restore);
    return f16_from_f32(uint4{x.x,x.y,y.x,y.y},uint4{z.x,z.y,v.x,v.y},scale);
}
// Bf16H (moe-kquant-bf16-activation-da16-v2): h is stored packed, BF16 [slot][output] per prompt row (gate/up's compact
// epilogue), and the slot maximum is the maximum of those BF16 values. The image word is f16_from_bf16 of the 8 stored
// values with the same scale: one 16-byte load per image word instead of two, half the h bytes written and read back.
template<unsigned Batch,unsigned TileOutputs=0U,bool Bf16H=false,class Rows>
__device__ __forceinline__ void da16_write_batch_image(const PrefillRows& view,unsigned batch,const Rows& rows,unsigned outputs,
    unsigned* arrive,uint4* image,unsigned& last,float* scale_of) {
    const unsigned t=threadIdx.x;
    const auto& csr=view.csr;
    // The body's own guard (bit 8 masked: it may be set by other CTAs meanwhile, the rest is fixed before the launch).
    if((csr.summary[0]&~projection_nonfinite)||batch>=csr.summary[2])return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE,"agent"); // this CTA's h stores and max |h| atomics before its arrival
    __syncthreads();
    if(t==0U)last=__hip_atomic_fetch_add(arrive+batch,1U,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==gridDim.x-1U?1U:0U;
    __syncthreads();
    if(!last)return; // CTA-uniform (LDS)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"agent"); // every tile's h and the final max |h| words
    const unsigned begin=csr.begins[batch],count=csr.begins[batch+1U]-begin,per=outputs/8U,total=count*per;
    // The down's a_scale of each (row, slot): ldexpf(1, f16_exponent(final max |h|)) (its rows.exponent, then ldexpf).
    if(t<count)scale_of[t]=ldexpf(1.0F,f16_exponent(__uint_as_float(static_cast<unsigned>(at(view.down_sums,rows.row[t])[rows.slot[t]]))));
    __syncthreads();
    if constexpr(TileOutputs!=0U) {
        for(unsigned i=t;i<total;i+=blockDim.x) {
            const unsigned a=i/per,c=i%per;
            image[static_cast<std::size_t>(begin+a)*per+c]=da16_h16_image_word<TileOutputs>(view,rows.row[a],rows.slot[a],outputs,c,
                scale_of[a]);
        }
        return;
    }
    // Two words per thread and trip, both loads issued before either store.
    for(unsigned i=t;i<total;i+=2U*blockDim.x) {
        const unsigned j=i+blockDim.x;
        const bool two=j<total;
        const unsigned a0=i/per,c0=i%per,a1=two?j/per:a0,c1=two?j%per:c0;
        if constexpr(Bf16H) {
            const auto* p0=reinterpret_cast<const std::uint16_t*>(at(view.output,rows.row[a0]))+static_cast<std::size_t>(rows.slot[a0])*outputs+8U*c0;
            const auto* p1=reinterpret_cast<const std::uint16_t*>(at(view.output,rows.row[a1]))+static_cast<std::size_t>(rows.slot[a1])*outputs+8U*c1;
            const uint4 w0=*reinterpret_cast<const uint4*>(p0);
            uint4 w1{};
            if(two)w1=*reinterpret_cast<const uint4*>(p1);
            image[static_cast<std::size_t>(begin+a0)*per+c0]=f16_from_bf16(w0,scale_of[a0]);
            if(two)image[static_cast<std::size_t>(begin+a1)*per+c1]=f16_from_bf16(w1,scale_of[a1]);
            continue;
        }
        const float* h0=at(view.output,rows.row[a0])+2ULL*rows.slot[a0]*outputs+8U*c0;
        const float* h1=at(view.output,rows.row[a1])+2ULL*rows.slot[a1]*outputs+8U*c1;
        const uint4 lo0=*reinterpret_cast<const uint4*>(h0),hi0=*reinterpret_cast<const uint4*>(h0+4);
        uint4 lo1{},hi1{};
        if(two){lo1=*reinterpret_cast<const uint4*>(h1);hi1=*reinterpret_cast<const uint4*>(h1+4);}
        image[static_cast<std::size_t>(begin+a0)*per+c0]=f16_from_f32(lo0,hi0,scale_of[a0]);
        if(two)image[static_cast<std::size_t>(begin+a1)*per+c1]=f16_from_f32(lo1,hi1,scale_of[a1]);
    }
}
