#pragma once
#ifdef __HIPCC__
// The existing row engine uses implicit size_t-to-grid conversions.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wconversion"
#include "strix/exec/tierstream_rows.cuh"
#pragma clang diagnostic pop
#endif
#include "nemochonk/tiers.hpp"

static int nemo_test() {
    namespace rows = strix::exec::gpu_rows;
    using Adapter = strix::nemochonk::EarlyExpert;
    constexpr size_t bytes = Adapter::matrix;
    constexpr unsigned width = 1536, hidden = 7168;
    Dispatcher d({0,bytes,0,0,bytes,bytes},1,hidden*sizeof(float));
    Slot full(2*bytes, (3*width+hidden)*sizeof(float));
    auto* input = static_cast<float*>(full.scratch);
    auto* act = input + width;
    auto* out = act + hidden;
    auto* mixed = out + width;
    auto combine = [&] {
        GPU(API(MemsetAsync)(mixed,0,width*4,full.stream));
        rows::accumulate<<<width/256,256,0,full.stream>>>(mixed,out,width,1.f,input,0);
    };
    auto* base = static_cast<unsigned char*>(full.weights);
    std::vector<unsigned char> host(2*bytes);
    std::vector<float> x(width), ref(width), got(width);
    for (unsigned j = 0; j < width; ++j) x[j] = float(int(j%13)-6)/32.f;
    GPU(API(Memcpy)(input,x.data(),width*4,API(MemcpyHostToDevice)));
    uint64_t gen = 0;
    for (auto format : {rows::Layout::planar,rows::Layout::b17}) {
        unsigned seed = 41;
        for (size_t j = 0; j < host.size(); ++j) {
            const bool scale = format == rows::Layout::planar ? j%bytes >= width*hidden/2 : j%17 == 0;
            seed = seed*1664525u+1013904223u;
            host[j] = scale ? 122 : static_cast<unsigned char>(seed >> 24);
        }
        GPU(API(Memcpy)(base,host.data(),host.size(),API(MemcpyHostToDevice)));
        rows::ExpertCall call{input,act,out,width,hidden,7.f,format};
        rows::device_expert({base,host.size()},call,full.stream);
        combine();
        full.drain();
        GPU(API(Memcpy)(ref.data(),mixed,width*4,API(MemcpyDeviceToHost)));
        GPU(API(Memset)(out,0,width*4));
        Adapter::begin(d,0,call);
        auto fence = Dispatcher::callback(&d,0,3,++gen,DG_READY_GATE_UP,host.data(),bytes);
        REQUIRE(fence.wait);
        REQUIRE(!Adapter::down(d,3,call,base,full.stream));
        Dispatcher::callback(&d,0,3,gen,DG_READY_FULL,host.data(),2*bytes);
        fence.wait(fence.data);
        REQUIRE(Adapter::down(d,3,call,base,full.stream));
        combine();
        full.drain();
        GPU(API(Memcpy)(got.data(),mixed,width*4,API(MemcpyDeviceToHost)));
        REQUIRE(std::isfinite(ref[0]) && ref[0] != 0.f);
        REQUIRE(!std::memcmp(ref.data(),got.data(),width*4));
        d.finish();
    }
    return 0;
}
