#include "strix/cuda/moe_mxfp4.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template<class T> T* managed(unsigned n) {
    T* p{};
    check(cudaMallocManaged(&p, sizeof(T)*n));
    return p;
}

static void run(unsigned n, bool fast) {
    constexpr unsigned H = 256, I = 128, S = H*I, B = 3*S/2 + 3*S/32;
    auto* arena = managed<unsigned char>(2*B);
    auto* x = managed<float>(n*H);
    auto* act = managed<float>(2*n*I);
    auto* raw = managed<float>(2*n*H);
    auto* routes = managed<unsigned>(6+4*n);
    auto* map = managed<int>(2);
    std::mt19937 rng(401);
    for (unsigned e = 0; e < 2; ++e)
        for (unsigned i = 0; i < B; ++i)
            arena[e*B+i] = static_cast<unsigned char>(i < 3*S/2 ? rng()%256 : 120+rng()%4);
    for (unsigned i = 0; i < n*H; ++i) x[i] = (int(rng()%201)-100) * (i < H ? .1f : .02f);
    const bool prompt = n > 8;
    map[0] = 1;
    map[1] = 0;
    routes[0] = prompt ? 0 : 1;
    routes[1] = prompt ? 1 : 0;
    routes[2] = 0;
    routes[3] = n;
    routes[4] = 2*n;
    routes[5] = 2;
    for (unsigned i = 0; i < 2*n; ++i) {
        routes[6+i] = i%n;
        routes[6+2*n+i] = 2*(i%n)+i/n;
    }
    strix::cuda::core::Mxfp4Routes v{arena, routes, routes+2, routes+6, routes+6+2*n, routes+5,
                                    x, act, raw, H, I, prompt ? 1U : 2U, 10.f, prompt ? map : nullptr};
    check(cudaMemset(raw, 0xff, 2*n*H*sizeof(float)));
    check(strix::cuda::core::enqueue_mxfp4(v, nullptr, fast));
    if (prompt) {
        v.first = 1;
        check(strix::cuda::core::enqueue_mxfp4(v, nullptr, fast));
    }
    check(cudaDeviceSynchronize());
    const std::vector<float> expected_act(act, act + 2*n*I), expected_raw(raw, raw + 2*n*H);
    {
        // Verify device-resolved single-group stage (direct=false) is bit-identical to enqueue_mxfp4.
        check(cudaMemset(act, 0xff, 2*n*I*sizeof(float)));
        check(cudaMemset(raw, 0xff, 2*n*H*sizeof(float)));
        auto vs = v;
        vs.groups = 1;
        for (unsigned g = 0; g < 2; ++g) {
            vs.first = g;
            check(strix::cuda::core::enqueue_mxfp4_stage(vs, nullptr, fast, true, false));
            check(strix::cuda::core::enqueue_mxfp4_stage(vs, nullptr, fast, false, false));
        }
        check(cudaDeviceSynchronize());
        if (std::memcmp(act, expected_act.data(), 2*n*I*sizeof(float)) ||
            std::memcmp(raw, expected_raw.data(), 2*n*H*sizeof(float)))
            throw std::runtime_error("device-resolved stage differs from enqueue_mxfp4");
    }
    if (fast) {
        v.packed_x = managed<unsigned char>(strix::cuda::core::mxfp4_prompt_bytes(n,H,2*n,I));
        v.input_rows = n;
        v.entries = 2*n;
        check(cudaMemset(act, 0xff, 2*n*I*sizeof(float)));
        check(cudaMemset(raw, 0xff, 2*n*H*sizeof(float)));
        if (prompt) {
            for (v.first = 0; v.first < 2; ++v.first)
                check(strix::cuda::core::enqueue_mxfp4(v, nullptr, true));
        } else {
            check(strix::cuda::core::pack_mxfp4_decode_input(v, nullptr));
            v.decode_input_ready = true;
            check(strix::cuda::core::enqueue_mxfp4(v, nullptr, true));
        }
        check(cudaDeviceSynchronize());
        if (std::memcmp(act, expected_act.data(), 2*n*I*sizeof(float)) ||
            std::memcmp(raw, expected_raw.data(), 2*n*H*sizeof(float)))
            throw std::runtime_error("packed FP8 differs from inline MMA");
        check(cudaFree(v.packed_x));
    }
    double error = 0, norm = 0;
    for (unsigned slot = 0; slot < 2*n; ++slot) {
        auto* base = arena + (1-slot%2)*B;
        auto dot = [&](unsigned plane, unsigned out, unsigned width, const float* input) {
            float sum = 0;
            for (unsigned i = 0; i < width; ++i) {
                unsigned pos = plane*S + out*width+i;
                unsigned code = (base[pos/2] >> (4*(pos%2))) & 15;
                constexpr float lut[]{0,.5f,1,1.5f,2,3,4,6};
                float w = std::ldexp(lut[code%8], int(base[3*S/2+pos/32])-127);
                sum += (code >= 8 ? -w : w)*input[i];
            }
            return sum;
        };
        std::vector<float> a(I);
        for (unsigned i = 0; i < I; ++i) {
            const float* input = x + (slot/2)*H;
            float g = std::min(dot(0,i,H,input),10.f);
            a[i] = g/(1+std::exp(-g))*std::clamp(dot(2,i,H,input),-10.f,10.f);
        }
        for (unsigned i = 0; i < H; ++i) {
            float ref = dot(1,i,I,a.data()), delta = raw[slot*H+i]-ref;
            if (!fast && !(std::abs(delta) <= .0003f*(1+std::abs(ref)))) throw std::runtime_error("FP32 mismatch");
            error += delta*delta;
            norm += ref*ref;
        }
    }
    std::printf("%s rows=%u relative L2=%g\n",fast?"FP8 candidate":"FP32",n,std::sqrt(error/norm));
    if (!(error < norm*(fast ? .025 : 1.e-9))) throw std::runtime_error("relative error");
    for (void* p : std::vector<void*>{arena,x,act,raw,routes,map}) check(cudaFree(p));
}

int main() try {
    for (bool fast : {false,true})
        for (unsigned n : {1U,2U,4U,6U,8U,137U}) run(n,fast);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
