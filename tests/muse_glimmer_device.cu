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
} // namespace

int main() try {
    constexpr unsigned k = 6656, n = 8, tokens = 16;
    auto* codes = buffer<unsigned>(k*n/8);
    auto* scales = buffer<__half>(k*n/256);
    auto* offsets = buffer<__half>(k*n/256);
    auto* blocks = buffer<std::uint8_t>(k*n/16);
    auto* x = buffer<float>(k*tokens);
    auto* y = buffer<float>(n*tokens*2);
    for (unsigned i = 0; i < k*n/8; ++i) codes[i] = 0x76543210U;
    for (unsigned i = 0; i < k*n/256; ++i) {
        scales[i] = __float2half(i % 2 ? .5F : 1.F);
        offsets[i] = __float2half(-.25F);
    }
    for (unsigned i = 0; i < k*n/16; ++i) blocks[i] = 0x38;
    for (unsigned i = 0; i < k*tokens; ++i) x[i] = static_cast<float>(i / k + 1);
    GPU(Stream_t) stream{};
    GPU(Graph_t) graph{};
    GPU(GraphExec_t) exec{};
    check(GPU(StreamCreate)(&stream));
    check(GPU(StreamBeginCapture)(stream,GPU(StreamCaptureModeGlobal)));
    strix::weight::packed_four_project<false><<<dim3(2,tokens),128,0,stream>>>(
        codes,scales,offsets,1,x,y,k);
    strix::weight::packed_four_project<true><<<dim3(2,tokens),128,0,stream>>>(
        codes,blocks,nullptr,.5F,x,y+n*tokens,k);
    check(GPU(StreamEndCapture)(stream,&graph));
    check(GPU(GraphInstantiate)(&exec,graph,nullptr,nullptr,0));
    for (unsigned pass = 0; pass < 2; ++pass) {
        x[0] = 1 + static_cast<float>(pass);
        check(GPU(GraphLaunch)(exec,stream));
        check(GPU(StreamSynchronize)(stream));
        for (unsigned i = 0; i < n*tokens; ++i) {
            const float m = static_cast<float>(i/n + 1);
            const float correction = i < n ? .25F * static_cast<float>(pass) : 0;
            if (y[i] != k * 3.25F * .75F * m - correction ||
                y[n*tokens+i] != k * 18.F / 16.F * m)
                throw std::runtime_error("packed projection mismatch");
        }
    }
    check(GPU(GraphExecDestroy)(exec));
    check(GPU(GraphDestroy)(graph));
    check(GPU(StreamDestroy)(stream));
    for (void* p : std::initializer_list<void*>{codes,scales,offsets,blocks,x,y}) check(GPU(Free)(p));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
