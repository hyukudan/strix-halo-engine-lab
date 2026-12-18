// hipcc -O3 -std=c++20 --offload-arch=gfx1151 -Iinclude -x hip tools/bench/packed_four_stream.cu
#include "strix/weight/formats/packed_four_tile.hpp"
#include <cstdio>
#include <stdexcept>
#include <vector>
#if defined(__HIPCC__)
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

int main() try {
    constexpr unsigned k=6656, n=65536, groups=n*k/256;
    int device=0;
    check(GPU(GetDevice)(&device));
#if defined(__HIPCC__)
    hipDeviceProp_t prop{};
#else
    cudaDeviceProp prop{};
#endif
    check(GPU(GetDeviceProperties)(&prop,device));
    std::printf("%s K=%u N=%u R=1\n",prop.name,k,n);
    std::vector<unsigned> data(n*k/8);
    unsigned seed=42;
    for (auto& word:data) word=seed=1664525U*seed+1013904223U;
    auto codes=upload(data);
    auto scales=upload(std::vector<__half>(groups,__float2half(.125F)));
    auto offsets=upload(std::vector<__half>(groups,__float2half(-7.5F)));
    auto x=upload(std::vector<float>(k,1.F));
    auto y=upload(std::vector<float>(n));
    auto launch=[&] {
        strix::weight::packed_four_tile<false,1><<<n/4,128>>>(
            reinterpret_cast<const uint4*>(codes),scales,offsets,1,x,y,k,1);
    };
    for (int i=0; i<10; ++i) launch();
    std::vector<float> result(n);
    check(GPU(Memcpy)(result.data(),y,n*sizeof(float),GPU(MemcpyDeviceToHost)));
    for (unsigned r=0; r<n; r+=257) {
        float sum=0;
        for (unsigned j=0; j<k; ++j)
            sum+=(float((data[(r*k+j)/8]>>(4*(j%8)))&15)-7.5F)*.125F;
        if (result[r]!=strix::weight::scalar_float::bf16_round(sum))
            throw std::runtime_error("projection mismatch");
    }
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
        std::printf("%.3f ms %.2f GB/s (codes + scale + offset)\n",ms/50,(n*k/2+groups*4)*50.0/ms/1e6);
    }
    check(GPU(EventDestroy)(begin));
    check(GPU(EventDestroy)(end));
    for (void* p:std::initializer_list<void*>{codes,scales,offsets,x,y}) check(GPU(Free)(p));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
