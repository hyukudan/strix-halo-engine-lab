#include "strix/cuda/moe_mxfp4.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cstring>
#include <stdexcept>
#include <random>
#include <algorithm>
using namespace strix::cuda::core;
static void check(cudaError_t s) { if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
template<class T> T* alloc(size_t n) {
    T* p{};
    check(cudaMalloc(&p, sizeof(T)*n));
    return p;
}
template<class T> void upload(T* p, const std::vector<T>& x) {
    check(cudaMemcpy(p,x.data(),sizeof(T)*x.size(),cudaMemcpyHostToDevice));
}
int main() try {
    constexpr unsigned H=5120,I=2304,B=3*H*I/32*17,K=6,N=64;
    auto arena=alloc<unsigned char>(size_t(N)*B);
    auto input=alloc<float>(32*H);
    auto act=alloc<float>(32*K*I), raw=alloc<float>(32*K*H);
    auto packed=alloc<unsigned char>(mxfp4_prompt_bytes(32,H,32*K,I));
    auto meta=alloc<unsigned>(1024);
    std::mt19937 rng(401);
    std::vector<unsigned char> weights(B);
    for (unsigned j=0;j<B;++j) weights[j]=static_cast<unsigned char>(j<3*H*I/2 ? rng()%256 : 119+rng()%4);
    for (unsigned e=0;e<N;++e) {
        weights[e]=static_cast<unsigned char>(e);
        upload(arena+size_t(e)*B,weights);
    }
    std::vector<float> x(32*H);
    for(auto& t:x) t=(int(rng()%201)-100)*.01f;
    upload(input,x);
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for(unsigned r:{1U,4U,8U,16U,32U}) {
        unsigned n=std::min(N,K*r);
        std::vector<unsigned> routes(1024);
        auto setup=[&](unsigned start,unsigned rows,unsigned groups) {
            unsigned j=0;
            for(unsigned e=0;e<n;++e) {
                unsigned first=j;
                for(unsigned i=0;i<rows*K;++i) {
                    unsigned id=i%K==0 ? 0 : 1+((start+i/K)*(K-1)+i%K-1)%(n-1);
                    if(id!=e) continue;
                    routes[140+j]=i/K;
                    routes[340+j++]=i;
                }
                if(first!=j) {
                    unsigned g=routes[600]++;
                    routes[g]=e;
                    routes[65+g]=first;
                    routes[66+g]=j;
                }
            }
            if(routes[600]!=groups) throw std::runtime_error("union");
            upload(meta,routes);
            routes[600]=0;
            return Mxfp4Routes{arena,meta,meta+65,meta+140,meta+340,meta+600,input+start*H,
                act+start*K*I,raw+start*K*H,H,I,groups,10.f,nullptr,0,packed,rows,rows*K};
        };
        n=std::min(n,1+r*(K-1));
        for(unsigned i=0;i<r;++i) {
            auto v=setup(i,1,K);
            check(pack_mxfp4_decode_input(v,nullptr));
            v.decode_input_ready=true;
            check(enqueue_mxfp4(v,nullptr,true));
        }
        auto read=[&] {
            std::vector<float> out(r*K*(H+I));
            check(cudaMemcpy(out.data(),raw,r*K*H*sizeof(float),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(out.data()+r*K*H,act,r*K*I*sizeof(float),cudaMemcpyDeviceToHost));
            return out;
        };
        auto ref=read();
        auto v=setup(0,r,n);
        for(int mode=0;mode<4;++mode) {
            auto run=[&] {
                if(mode) {
                    check(pack_mxfp4_decode_input(v,nullptr));
                    v.decode_input_ready=true;
                }
                if(mode<2) check(enqueue_mxfp4(v,nullptr,true));
                else {
                    unsigned passes=mode-1;
                    for(unsigned pass=0;pass<passes;++pass) {
                        Mxfp4Subset sub{};
                        static_cast<Mxfp4Routes&>(sub)=v;
                        sub.groups=0;
                        for(unsigned i=pass;i<n;i+=passes)
                            sub.index[sub.groups++]=static_cast<unsigned char>(i);
                        check(enqueue_mxfp4_subset(sub,nullptr));
                    }
                }
            };
            check(cudaMemset(raw,255,r*K*H*sizeof(float)));
            check(cudaMemset(act,255,r*K*I*sizeof(float)));
            run();
            auto out=read();
            if(std::memcmp(out.data(),ref.data(),ref.size()*sizeof(float))) throw std::runtime_error("parity");
            std::vector<float> times;
            for(int j=0;j<7;++j) {
                check(cudaEventRecord(a));
                for(int i=0;i<50;++i) run();
                check(cudaEventRecord(b));
                check(cudaEventSynchronize(b));
                float ms;
                check(cudaEventElapsedTime(&ms,a,b));
                times.push_back(ms/50);
            }
            std::sort(times.begin(),times.end());
            std::printf("R=%u groups=%u mode=%d ms=%.6f GB/s=%.1f range=%.6f-%.6f exact\n",
                        r,n,mode,times[3],double(n)*B/1e6/times[3],times.front(),times.back());
        }
    }
} catch(const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
