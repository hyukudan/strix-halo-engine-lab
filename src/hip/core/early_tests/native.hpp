#pragma once
#ifdef __HIPCC__
#include "strix/moe/hip_routed_views.hpp"
#else
#include "strix/cuda/moe_mxfp4.hpp"
#endif
#include <cmath>

static int native_test() {
    constexpr unsigned h = 5120, i = 2304;
#ifdef __HIPCC__
    constexpr auto layout = ordered;
#else
    constexpr size_t elements = h*i;
    constexpr MatrixLayout layout{0,elements/2,elements,elements/2,elements/2,elements/2,elements/32};
#endif
    static_assert(layout.total() == 3*m && layout.cut() == 2*m);
    Dispatcher dispatcher(layout, 1, 256 + i*4);
    Slot full(3*m, 256 + (h*4 + i)*4);
    auto* weights = static_cast<unsigned char*>(full.weights);
    auto* one = full.single_route();
    auto* input = reinterpret_cast<float*>(full.payload() + i*4);
    auto* output = input + h;
    auto q = full.stream;
    std::vector<unsigned char> data(3*m);
    std::vector<float> x(h), ref(h), got(h);
    unsigned seed = 41;
    auto random_byte = [&] {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<unsigned char>(seed >> 24);
    };
#ifdef __HIPCC__
    using namespace strix::ds41;
    GateUpView g{};
    g.hidden = h;
    g.inter = i;
    g.row_bytes = h/32*17;
    g.routes = {one,one,one,one,1,1,one+1};
    auto* codes = reinterpret_cast<int8_t*>(output+h);
    auto* scales = reinterpret_cast<float*>(codes+h);
    g.codes = codes;
    g.deltas = scales;
    RoutesProductView d{};
    d.routes = g.routes;
    d.width = i;
    d.outputs = h;
    d.row_bytes = i/32*17;
    d.weights = weights+m;
    d.out = output;
    auto views = [&](Slot& slot) {
        auto v = g;
        v.gate = slot.weights;
        v.up = static_cast<unsigned char*>(slot.weights)+2*m;
        v.act_codes = reinterpret_cast<int8_t*>(slot.payload());
        v.act_deltas = reinterpret_cast<float*>(slot.payload()+i);
        v.act_sums = reinterpret_cast<int32_t*>(slot.payload()+i+i/8);
        return v;
    };
    auto launch = [&](Slot& slot, int) {
        enqueue_gate_up(WeightFormat::mxfp4,views(slot),slot.stream);
        return true;
    };
#else
    using namespace strix::cuda::core;
    Mxfp4Routes v{weights,one,one,one,one,one+1,input,reinterpret_cast<float*>(full.payload()),
                  output,h,i,1,10.f};
    auto launch = [&](Slot& slot, int) {
        auto a = v;
        a.arena = static_cast<unsigned char*>(slot.weights);
        a.act = reinterpret_cast<float*>(slot.payload());
        GPU(enqueue_mxfp4_stage(a,slot.stream,false,true));
        return true;
    };
#endif
    for (int l = 0; l < 4; ++l) {
        for (auto& f : x) f = float(int(random_byte())-128)/128.f;
        for (size_t j = 0; j < data.size(); ++j) {
#ifdef __HIPCC__
            bool scale = j%17 == 0;
#else
            bool scale = j >= 3*elements/2;
#endif
            data[j] = scale ? static_cast<unsigned char>(119+random_byte()%6) : random_byte();
        }
        GPU(API(MemcpyAsync)(weights,data.data(),data.size(),API(MemcpyHostToDevice),q));
        GPU(API(MemcpyAsync)(input,x.data(),h*4,API(MemcpyHostToDevice),q));
#ifdef __HIPCC__
        enqueue_quantize_a8(input,h,1,h,codes,scales,reinterpret_cast<int32_t*>(scales+h/32),q);
        auto a = views(full);
        d.codes = a.act_codes;
        d.deltas = a.act_deltas;
        enqueue_short_b17(a,d,q);
#else
        GPU(enqueue_mxfp4(v,q,false));
#endif
        full.drain();
        GPU(API(Memcpy)(ref.data(),output,h*4,API(MemcpyDeviceToHost)));
        GPU(API(Memset)(output,0,h*4));
        dispatcher.begin(l,launch);
        auto f = Dispatcher::callback(&dispatcher,l,0,unsigned(l),DG_READY_GATE_UP,data.data(),2*m);
        REQUIRE(f.wait);
        Dispatcher::callback(&dispatcher,l,0,unsigned(l),DG_READY_FULL,data.data(),3*m);
        auto* result = dispatcher.verified(0);
        REQUIRE(result);
        f.wait(f.data);
#ifdef __HIPCC__
        auto b = views(*result);
        d.codes = b.act_codes;
        d.deltas = b.act_deltas;
        enqueue_routes_product(WeightFormat::mxfp4,d,q);
#else
        auto b = v;
        b.act = reinterpret_cast<float*>(result->payload());
        GPU(enqueue_mxfp4_stage(b,q,false,false));
#endif
        full.drain();
        GPU(API(Memcpy)(got.data(),output,h*4,API(MemcpyDeviceToHost)));
        REQUIRE(std::isfinite(ref[0]) && ref[0] != 0.f);
        REQUIRE(!std::memcmp(ref.data(),got.data(),h*4));
        dispatcher.finish();
    }
    return 0;
}
