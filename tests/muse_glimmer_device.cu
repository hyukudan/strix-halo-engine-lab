#ifdef STRIX_PACKED_ROWS_SM120
#include "cuda/core/arch/sm120/four_prefill.cuh"
#include "cuda/core/arch/sm120/four_lt.cuh"
#include <cstring>
#include "cuda/core/arch/sm120/gqa_rows.cuh"
#endif
#include "strix/exec/dense_step_device.hpp"
#include "strix/exec/gqa_step_device.hpp"
#include "strix/weight/formats/packed_four_device.hpp"
#include <cstdio>
#include <stdexcept>

#if defined(__HIPCC__)
#define GPU(name) hip##name
#else
#define GPU(name) cuda##name
#endif

namespace {
void check(GPU(Error_t) status) {
    if (status != GPU(Success)) throw std::runtime_error(GPU(GetErrorString)(status));
}
template<class T>
T* buffer(unsigned n) {
    T* p = nullptr;
    check(GPU(MallocManaged)(reinterpret_cast<void**>(&p), n * sizeof(T)));
    return p;
}
#ifdef STRIX_PACKED_ROWS_SM120
void check_attention() {
    constexpr unsigned rows=69, heads=4, kv=2, slots=131;
    unsigned* start=buffer<unsigned>(1);
    auto cache=buffer<__half>(slots*kv*256);
    auto q=buffer<float>(rows*heads*128), ref=buffer<float>(rows*heads*128);
    auto gate=buffer<float>(rows*heads*128);
    for (unsigned i=0;i<slots*kv*256;++i) cache[i]=__float2half(float(int(i%47)-23)*.03125F);
    for (unsigned window : {0U,37U}) {
        *start=window?125:55;
        for (unsigned i=0;i<rows*heads*128;++i) {
            q[i]=ref[i]=float(int(i%31)-15)*.0625F;
            gate[i]=float(int(i%19)-9)*.125F;
        }
        strix::exec::dense_step::causal_gate<<<dim3(heads,rows),32>>>(ref,gate,cache,start,slots,window,heads,kv);
        strix::cuda::core::sm120::causal_rows<<<dim3(heads,(rows+15)/16),256>>>(q,gate,cache,start,slots,window,heads,kv,rows);
        check(cudaDeviceSynchronize());
        if (std::memcmp(q,ref,rows*heads*128*sizeof(float))) throw std::runtime_error("GQA prefill mismatch");
        for (unsigned i=0;i<rows*heads*128;++i) q[i]=float(int(i%31)-15)*.0625F;
        strix::cuda::core::sm120::tensor_attention<<<dim3(heads,(rows+63)/64),128>>>(
            q,gate,cache,start,slots,window,heads,kv,rows);
        check(cudaDeviceSynchronize());
        for (unsigned i=0;i<rows*heads*128;++i)
            if (!(fabsf(q[i]-ref[i])<=.002F)) throw std::runtime_error("tensor GQA mismatch");
    }
    namespace sm=strix::cuda::core::sm120;
    auto partial=buffer<sm::PartialAttention>(heads*16*sm::kv_splits);
    for (unsigned count : {1U,4U,8U,16U}) {
        for (unsigned i=0;i<count*heads*128;++i) q[i]=float(int(i%31)-15)*.0625F;
        sm::split_attention(q,gate,cache,start,slots,37,heads,kv,count,0,partial,nullptr);
        check(cudaDeviceSynchronize());
        for (unsigned i=0;i<count*heads*128;++i)
            if (!(fabsf(q[i]-ref[i])<=.001F)) throw std::runtime_error("split GQA mismatch");
    }
    check(cudaFree(partial));
    for (void* p : std::initializer_list<void*>{start,cache,q,ref,gate}) check(cudaFree(p));
}

void check_prefill() {
    namespace sm = strix::cuda::core::nvfp4::sm120;
    constexpr unsigned n=128, rows=128, k=1024;
    auto w=buffer<unsigned>(n*k/8), a=buffer<unsigned>(rows*k/8);
    auto ws=buffer<unsigned>(n*k/64), as=buffer<unsigned>(rows*k/64);
    auto scales=buffer<__half>(n*k/256), offsets=buffer<__half>(n*k/256);
    auto x=buffer<float>(rows*k), y=buffer<float>(rows*n), ref=buffer<float>(rows*n);
    unsigned seed=17;
    auto next=[&] { return seed=1664525U*seed+1013904223U; };
    for (unsigned i=0;i<n*k/8;++i) w[i]=next();
    for (unsigned i=0;i<rows*k/8;++i) a[i]=next();
    for (unsigned i=0;i<n*k/64;++i) ws[i]=0x30303030U+(next()&0x0f0f0f0fU);
    for (unsigned i=0;i<rows*k/64;++i) as[i]=0x30303030U+(next()&0x0f0f0f0fU);
    for (unsigned i=0;i<n*k/256;++i) {
        scales[i]=__float2half(float(next()>>24)*.001F);
        offsets[i]=__float2half(float(next()>>24)*.01F-8.F);
    }
    for (unsigned i=0;i<rows*k;++i) x[i]=float(next()>>16)*.0001F-3.F;
    sm::packed_rows<4><<<dim3(2,rows/32),128>>>(w,ws,a,as,ref,k,rows,.25F);
    sm::project_four<true>(w,ws,nullptr,a,as,y,n,k,rows,1,.25F,nullptr);
    check(cudaDeviceSynchronize());
    if (std::memcmp(y,ref,rows*n*sizeof(float))) throw std::runtime_error("FP4 prefill mismatch");
    for (unsigned count : {1U,4U,8U,16U}) {
        check(cudaMemset(y,0,count*n*sizeof(float)));
        sm::project_four<true>(w,ws,nullptr,a,as,y,n,k,count,1,.25F,nullptr);
        check(cudaDeviceSynchronize());
        if (std::memcmp(y,ref,count*n*sizeof(float))) throw std::runtime_error("FP4 streaming mismatch");
    }
    sm::FourLtRows lt(rows,{{n,k}});
    if (!lt.project(w,ws,a,as,y,n,k,rows,.25F,nullptr)) throw std::runtime_error("missing FP4 plan");
    check(cudaDeviceSynchronize());
    if (std::memcmp(y,ref,rows*n*sizeof(float))) throw std::runtime_error("FP4 scale layout mismatch");
    auto tmp=buffer<unsigned char>(rows*k/2+rows*k/16);
    strix::exec::dense_step::quantize<<<rows*k/16,16>>>(x,nullptr,16,.00390625F,tmp,tmp+rows*k/2);
    sm::pack_groups<<<rows*k/256,128>>>(x,reinterpret_cast<unsigned char*>(a),
        reinterpret_cast<unsigned char*>(as),rows*k/2,.00390625F);
    check(cudaDeviceSynchronize());
    if (std::memcmp(tmp,a,rows*k/2) || std::memcmp(tmp+rows*k/2,as,rows*k/16))
        throw std::runtime_error("activation packing mismatch");
    check(cudaFree(tmp));
    for (unsigned parts : {1U,2U}) {
        sm::fractional_rows<<<dim3(2,rows/16),128>>>(reinterpret_cast<unsigned char*>(w),scales,offsets,x,ref,k,rows,parts);
        sm::project_four<false>(w,scales,offsets,x,nullptr,y,n,k,rows,parts,1.F,nullptr);
        check(cudaDeviceSynchronize());
        if (std::memcmp(y,ref,rows*n*sizeof(float))) throw std::runtime_error("INT4 prefill mismatch");
        for (unsigned count : {1U,4U,8U,13U,16U}) {
            check(cudaMemset(y,0,count*n*sizeof(float)));
            sm::project_four<false>(w,scales,offsets,x,nullptr,y,n,k,count,parts,1.F,nullptr);
            check(cudaDeviceSynchronize());
            if (std::memcmp(y,ref,count*n*sizeof(float))) throw std::runtime_error("INT4 verify mismatch");
        }
    }
    for (void* p : std::initializer_list<void*>{w,a,ws,as,scales,offsets,x,y,ref}) check(cudaFree(p));
}
#endif
} // namespace

int main() try {
#ifdef STRIX_PACKED_ROWS_SM120
    check_prefill();
    check_attention();
#endif
    constexpr unsigned k = 6656, n = 8, tokens = 16;
    auto* codes = buffer<unsigned>(k*n/8);
    auto* scales = buffer<__half>(k*n/256);
    auto* offsets = buffer<__half>(k*n/256);
    auto* blocks = buffer<std::uint8_t>(k*n/16);
    auto* x = buffer<float>(k*tokens);
    auto* y = buffer<float>(n*tokens*4);
    auto* pos=buffer<unsigned>(1);
    auto* cache=buffer<__half>(20*256);
    auto* query=buffer<float>(tokens*128);
    auto* key=buffer<float>(tokens*128);
    auto* value=buffer<float>(tokens*128);
    auto* gate=buffer<float>(tokens*128);
    auto* winner=buffer<unsigned>(tokens);
    for (unsigned i=0; i<20*256; ++i) cache[i]=__float2half(0);
    for (unsigned i=0; i<tokens*128; ++i) {
        key[i]=gate[i]=0;
        value[i]=float(2*(i/128+1));
    }
    for (unsigned i = 0; i < k*n/8; ++i) codes[i] = 0x76543210U;
    for (unsigned i = 0; i < k*n/256; ++i) {
        scales[i] = __float2half(i % 2 ? .5F : 1.F);
        offsets[i] = __float2half(-.25F);
    }
    for (unsigned i = 0; i < k*n/16; ++i) blocks[i] = 0x38;
    for (unsigned i = 0; i < k*tokens; ++i) x[i] = static_cast<float>(i / k + 1);
#ifdef STRIX_PACKED_ROWS_SM120
    // Distinct row scales exercise both halves of each MMA fragment.
    auto* tiled=buffer<float>(tokens*128);
    auto* fractional=buffer<float>(tokens*64);
    auto* a=buffer<unsigned>(64*8);
    auto* sa=buffer<unsigned>(64);
    auto* b=buffer<unsigned>(tokens*8);
    auto* sb=buffer<unsigned>(tokens);
    auto* mma=buffer<float>(64*(tokens+1));
    for (unsigned i=0; i<64; ++i) {
        sa[i]=(i%2?0x38383838U:0x30303030U);
        for (unsigned j=0; j<8; ++j) a[i*8+j]=(i%16<8?0x22222222U:0x44444444U);
    }
    for (unsigned i=0; i<tokens; ++i) {
        sb[i]=i%2?0x30303030U:0x38383838U;
        for (unsigned j=0; j<8; ++j) b[i*8+j]=i<8?0x22222222U:0x44444444U;
    }
#endif
    GPU(Stream_t) stream{};
    GPU(Graph_t) graph{};
    GPU(GraphExec_t) exec{};
    check(GPU(StreamCreate)(&stream));
    check(GPU(StreamBeginCapture)(stream,GPU(StreamCaptureModeGlobal)));
    strix::weight::packed_four_project<false><<<dim3(2,tokens),128,0,stream>>>(
        codes,scales,offsets,1,x,y,k);
    strix::weight::packed_four_project<true><<<dim3(2,tokens),128,0,stream>>>(
        codes,blocks,nullptr,.5F,x,y+n*tokens,k);
    strix::weight::packed_four_tile<false,4><<<dim3(2,tokens/4),128,0,stream>>>(
        reinterpret_cast<uint4*>(codes),scales,offsets,1,x,y+2*n*tokens,k,1);
    strix::weight::packed_four_tile<true,1><<<dim3(2,tokens),128,0,stream>>>(
        reinterpret_cast<uint4*>(codes),blocks,nullptr,.5F,x,y+3*n*tokens,k,1);
    namespace op=strix::exec::dense_step;
    op::store_heads<<<dim3(2,tokens),64,0,stream>>>(query,key,value,cache,pos,20,1,1,500000,false);
    op::causal_gate<<<dim3(1,tokens),32,0,stream>>>(query,gate,cache,pos,20,4,1,1);
    op::capped_argmax<<<tokens,256,0,stream>>>(query,128,.19611614F,20,winner);
#ifdef STRIX_PACKED_ROWS_SM120
    strix::cuda::core::sm120::causal_rows<<<dim3(1,1),256,0,stream>>>(tiled,gate,cache,pos,20,4,1,1,tokens-1);
    // Two 256-column panels, with a different scale per output channel.
    strix::cuda::core::nvfp4::sm120::fractional_rows<<<1,128,0,stream>>>(
        reinterpret_cast<unsigned char*>(codes),scales,offsets,x,fractional,512,tokens,2);
    strix::cuda::core::nvfp4::sm120::packed_rows<2><<<1,128,0,stream>>>(a,sa,b,sb,mma,64,tokens,.25F);
    strix::cuda::core::nvfp4::sm120::packed_rows<<<1,128,0,stream>>>(a,sa,b,sb,mma+64*tokens,64,1,.25F);
#endif
    check(GPU(StreamEndCapture)(stream,&graph));
    check(GPU(GraphInstantiate)(&exec,graph,nullptr,nullptr,0));
    for (unsigned pass = 0; pass < 2; ++pass) {
        // Replay after keeping only the first two rows, across wrap.
        *pos=18+pass*2;
        for (unsigned i=0; i<tokens*128; ++i) query[i]=0;
#ifdef STRIX_PACKED_ROWS_SM120
        for (unsigned i=0; i<tokens*128; ++i) tiled[i]=0;
#endif
        x[0] = 1 + static_cast<float>(pass);
        check(GPU(GraphLaunch)(exec,stream));
        check(GPU(StreamSynchronize)(stream));
#ifdef STRIX_PACKED_ROWS_SM120
        for (unsigned i=0; i<(tokens-1)*128; ++i)
            if (tiled[i]!=query[i]) throw std::runtime_error("tiled GQA rollback mismatch");
        for (unsigned r=0; r<tokens; ++r)
            for (unsigned i=0; i<64; ++i) {
                float sum=0;
                for (unsigned j=0; j<512; ++j)
                    sum+=(float(j%8)-.25F)*x[r*512+j];
                if (fractional[r*64+i]!=strix::weight::scalar_float::bf16_round(sum*(i%2?.5F:1.F)))
                    throw std::runtime_error("fractional MMA panel mismatch");
            }
#endif
        if (query[0]!=(pass?1.F:.25F) || query[15*128]!=14.5F || winner[0]!=0)
            throw std::runtime_error("GQA rollback or argmax mismatch");
        for (unsigned i = 0; i < n*tokens; ++i) {
            for (unsigned part=0; part<2; ++part) {
                auto j=i+part*n*tokens;
                if (y[j+2*n*tokens]!=strix::weight::scalar_float::bf16_round(y[j]))
                    throw std::runtime_error("tiled projection mismatch");
            }
            const float m = static_cast<float>(i/n + 1);
            const float correction = i < n ? .25F * static_cast<float>(pass) : 0;
            if (y[i] != k * 3.25F * .75F * m - correction ||
                y[n*tokens+i] != k * 18.F / 16.F * m)
                throw std::runtime_error("packed projection mismatch");
        }
    }
#ifdef STRIX_PACKED_ROWS_SM120
    for (unsigned r=0; r<=tokens; ++r)
        for (unsigned i=0; i<64; ++i) {
            unsigned row=r%tokens;
            float expected=16.F*(i%2?1.F:.5F)*(i%16<8?1.F:2.F)*(row%2?.5F:1.F)*(row<8?1.F:2.F);
            if (mma[64*r+i]!=expected) throw std::runtime_error("native FP4 projection mismatch");
        }
    for (void* p : std::initializer_list<void*>{a,sa,b,sb,mma,tiled,fractional}) check(GPU(Free)(p));
#endif
    check(GPU(GraphExecDestroy)(exec));
    check(GPU(GraphDestroy)(graph));
    check(GPU(StreamDestroy)(stream));
    for (void* p : std::initializer_list<void*>{codes,scales,offsets,blocks,x,y,pos,cache,query,key,value,gate,winner}) check(GPU(Free)(p));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
