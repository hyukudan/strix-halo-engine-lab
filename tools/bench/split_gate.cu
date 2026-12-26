#include "attn_core/split_gate.hpp"
#include "strix/exec/gqa_step_device.hpp"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace op=strix::exec::dense_step;
void check(hipError_t e) {
    if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
template<class T>
T* upload(const std::vector<T>& data) {
    T* p{};
    check(hipMalloc(&p,data.size()*sizeof(T)));
    check(hipMemcpy(p,data.data(),data.size()*sizeof(T),hipMemcpyHostToDevice));
    return p;
}

void run(unsigned length, unsigned rows, unsigned heads, unsigned window) {
    unsigned kv=heads/16, capacity=window ? window+256 : length;
    unsigned count=rows*heads*128;
    std::vector<__half> cache(capacity*kv*256);
    std::vector<float> q(count), ref(count), out(count);
    for (unsigned i=0;i<cache.size();++i) cache[i]=__float2half(sinf(float(i)*.017F));
    for (unsigned i=0;i<count;++i) q[i]=cosf(float(i)*.011F);
    auto x=upload(q), gate=upload(q);
    auto k=upload(cache);
    auto start=upload<unsigned>({length-rows});
    auto workspace=upload(std::vector<float>(rows*heads*strix::attn_core::split_decode::gate_workspace));
    hipEvent_t a{},b{};
    check(hipEventCreate(&a));
    check(hipEventCreate(&b));
    auto measure=[&](bool split) {
        auto launch=[&] {
            if (split) strix::attn_core::split_decode::split_gate(x,gate,k,start,capacity,window,heads,kv,rows,workspace,nullptr);
            else if (rows==16)
                op::causal_gate<4,4><<<heads,128>>>(x,gate,k,start,capacity,window,heads,kv);
            else op::causal_gate<<<dim3(heads,rows),32>>>(x,gate,k,start,capacity,window,heads,kv);
        };
        check(hipMemcpy(x,q.data(),count*sizeof(float),hipMemcpyHostToDevice));
        launch();
        check(hipMemcpy(split?out.data():ref.data(),x,count*sizeof(float),hipMemcpyDeviceToHost));
        check(hipEventRecord(a));
        for (int i=0;i<30;++i) {
            check(hipMemcpyAsync(x,gate,count*sizeof(float),hipMemcpyDeviceToDevice));
            launch();
        }
        check(hipEventRecord(b));
        check(hipEventSynchronize(b));
        float ms{};
        check(hipEventElapsedTime(&ms,a,b));
        return ms*1000/30;
    };
    float before=measure(false), after=measure(true), error=0;
    for (unsigned i=0;i<count;++i) {
        float diff=fabsf(ref[i]-out[i]);
        if (!(diff<=.004F)) throw std::runtime_error("attention mismatch");
        error=fmaxf(error,diff);
    }
    std::printf("S=%u R=%u H=%u W=%u %.2f -> %.2f us max_abs=%g\n",
                length,rows,heads,window,before,after,error);
    check(hipEventDestroy(a));
    check(hipEventDestroy(b));
    for (void* p:std::initializer_list<void*>{x,gate,k,start,workspace}) check(hipFree(p));
}
int main() {
    for (unsigned h:{32U,16U})
        for (unsigned r:{1U,4U,16U}) {
            run(1024,r,h,0);
            run(4096,r,h,0);
            run(4096,r,h,2048);
        }
}
