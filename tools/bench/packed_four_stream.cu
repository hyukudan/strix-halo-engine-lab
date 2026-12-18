// hipcc -O3 -std=c++20 --offload-arch=gfx1151 -Iinclude -x hip tools/bench/packed_four_stream.cu
#include "strix/weight/formats/packed_four_tile.hpp"
#if defined(__CUDACC__) && __CUDACC_VER_MAJOR__ >= 13 && defined(STRIX_PACKED_ROWS_SM120)
#include "cuda/core/arch/sm120/packed_four_rows.cuh"
#define BENCH_NATIVE_FP4
#endif
#include <string_view>
#include <cstdio>
#include <stdexcept>
#include <vector>
#if defined(__HIPCC__)
#include "strix/weight/formats/fractional_wmma.hpp"
#define GPU(name) hip##name
#else
#define GPU(name) cuda##name
#endif

namespace {
void check(GPU(Error_t) status) {
    if (status!=GPU(Success)) throw std::runtime_error(GPU(GetErrorString)(status));
}
template<class T>
T* upload(const std::vector<T>& data) {
    T* p{};
    check(GPU(Malloc)(reinterpret_cast<void**>(&p),data.size()*sizeof(T)));
    check(GPU(Memcpy)(p,data.data(),data.size()*sizeof(T),GPU(MemcpyHostToDevice)));
    return p;
}
}

// Logical bytes count a matrix once per launch, even when a smaller
// physical tile reads it several times. Use different inputs for every row.
template<bool Nv, unsigned Rows, bool Native=false, bool Wmma=false>
void run() {
    constexpr unsigned k=6656, n=65536, groups=n*k/256;
    int device=0;
    check(GPU(GetDevice)(&device));
#if defined(__HIPCC__)
    hipDeviceProp_t prop{};
#else
    cudaDeviceProp prop{};
#endif
    check(GPU(GetDeviceProperties)(&prop,device));
    std::printf("%s K=%u N=%u R=%u %s\n",prop.name,k,n,Rows,
        Native?"NVFP4 W4A4":Nv?"NVFP4 W4A16":"fractional INT4");
    std::vector<unsigned> data(n*k/8);
    unsigned seed=42;
    for (auto& word:data) word=seed=1664525U*seed+1013904223U;
    auto codes=upload(data);
    void* scales=nullptr;
    __half* offsets=nullptr;
    if constexpr (Nv) scales=upload(std::vector<unsigned char>(n*k/16,0x38));
    else {
        scales=upload(std::vector<__half>(groups,__float2half(.125F)));
        offsets=upload(std::vector<__half>(groups,__float2half(-7.5F)));
    }
    std::vector<float> input(k*Rows);
    std::vector<unsigned> packed(k*Rows/8);
    for (unsigned r=0;r<Rows;++r) {
        for (unsigned j=0;j<k;++j) input[r*k+j]=r%2 ? .5F : 1.F;
        for (unsigned j=0;j<k/8;++j) packed[r*k/8+j]=r%2 ? 0x11111111U : 0x22222222U;
    }
    auto x=upload(input);
    auto a=upload(packed);
    auto blocks=upload(std::vector<unsigned>(k*Rows/64,0x38383838U));
    auto y=upload(std::vector<float>(n*Rows));
    float* fragments=Wmma ? upload(input) : nullptr;
    auto launch=[&] {
#ifdef BENCH_NATIVE_FP4
        if constexpr (Native) {
            strix::cuda::core::nvfp4::sm120::packed_rows<<<dim3(n/64,(Rows+7)/8),128>>>(
                codes,static_cast<unsigned*>(scales),a,blocks,y,k,Rows,1.F);
            return;
        }
#endif
#if defined(__HIPCC__)
        if constexpr (Wmma) {
            strix::weight::fractional_fragments<<<Rows*k/256,16>>>(x,fragments);
            strix::weight::fractional_wmma<<<dim3(n/16,(Rows+15)/16),256>>>(
                codes,static_cast<const __half*>(scales),offsets,fragments,y,k,Rows,1,true);
            return;
        }
#endif
        constexpr unsigned tile=Rows==1 ? 1 : 4;
        strix::weight::packed_four_tile<Nv,tile><<<dim3(n/4,Rows/tile),128>>>(
            reinterpret_cast<const uint4*>(codes),scales,offsets,1,x,y,k,1);
    };
    for (int i=0; i<10; ++i) launch();
    std::vector<float> result(n*Rows);
    check(GPU(Memcpy)(result.data(),y,result.size()*sizeof(float),GPU(MemcpyDeviceToHost)));
    for (unsigned r=0; r<n; r+=257) {
        float sum=0;
        for (unsigned j=0; j<k; ++j) {
            const auto code=(data[(r*k+j)/8]>>(4*(j%8)))&15;
            sum+=Nv ? strix::weight::scalar_float::e2m1(static_cast<unsigned char>(code))
                    : (float(code)-7.5F)*.125F;
        }
        for (unsigned t=0;t<Rows;++t)
            if (result[t*n+r]!=strix::weight::scalar_float::bf16_round(sum*input[t*k]))
                throw std::runtime_error("projection mismatch");
    }
    constexpr unsigned bytes=n*k/2+(Nv?n*k/16:groups*4);
    GPU(Event_t) begin{}, end{};
    check(GPU(EventCreate)(&begin));
    check(GPU(EventCreate)(&end));
    for (int sample=0; sample<5; ++sample) {
        check(GPU(EventRecord)(begin));
        for (int i=0; i<50; ++i) launch();
        check(GPU(EventRecord)(end));
        check(GPU(EventSynchronize)(end));
        float ms=0;
        check(GPU(EventElapsedTime)(&ms,begin,end));
        std::printf("%.3f ms %.2f GB/s (codes + metadata)\n",ms/50,bytes*50.0/ms/1e6);
    }
    check(GPU(EventDestroy)(begin));
    check(GPU(EventDestroy)(end));
    for (void* p:std::initializer_list<void*>{codes,scales,offsets,x,y,a,blocks,fragments}) if (p) check(GPU(Free)(p));
}

int main(int argc,char** argv) try {
    if (argc==1) run<false,1>();
#if defined(__HIPCC__)
    else if (argc==2 && std::string_view(argv[1])=="--wmma") {
        run<false,1>();
        run<false,4,false,true>();
        run<false,8,false,true>();
        run<false,16,false,true>();
        run<false,64,false,true>();
        run<false,256,false,true>();
    }
#endif
    else if (argc==2 && std::string_view(argv[1])=="--matrix") {
        run<false,1>();
        run<false,16>();
        run<true,1>();
        run<true,16>();
#ifdef BENCH_NATIVE_FP4
        run<true,1,true>();
        run<true,16,true>();
#endif
    } else throw std::invalid_argument("expected --matrix or no arguments");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
