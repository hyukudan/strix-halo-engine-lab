#pragma once

#include "strix/exec/gpu_rows.cuh"
#include "strix/models/nemochonk/nano_dflash_runtime.hpp"
#include "strix/spec/dflash_cuda.cuh"

namespace strix::models::nemochonk::nano_dflash::cuda_block {
namespace kernels = strix::spec::dflash_cuda;
namespace gr = strix::spec::eagle3_gru;
using strix::exec::gpu_rows::Buffer;

struct Draft {
    DFlashView v;
    std::vector<DFlashLayer> layers;
    Buffer<float> weights, work;
    Buffer<gr::Workspace> head{4};
    std::unique_ptr<Buffer<float>> down;

    explicit Draft(const DFlashRuntime& runtime)
        : v(runtime.view()), layers(v.layers, v.layers + v.depth), weights(runtime.weights()),
          work(46*v.d + std::max(v.taps, 4*v.rank)) {
        if (v.k != 4 || v.taps != gr::taps || v.vocab != gr::vocab)
            throw std::invalid_argument("expected Nano K4 DFlash bundle");
        // Materialize the tied transpose once so both directions use coalesced loads.
        if (v.rank) {
            std::vector<float> transpose(v.rank * v.d);
            for (size_t i = 0; i < v.d; ++i)
                for (size_t j = 0; j < v.rank; ++j)
                    transpose[j*v.d+i] = v.weights[v.up+i*v.rank+j];
            down = std::make_unique<Buffer<float>>(std::span<const float>(transpose));
        }
        v.layers = layers.data();
        v.weights = weights.p;
    }

    template<int K>
    void score(const float* input, float* tmp, cudaStream_t stream) {
        const unsigned r = unsigned(v.rank ? v.rank : v.d);
        if (v.rank) {
            kernels::project<K><<<(r+3)/4,128,0,stream>>>(input, down->p, tmp, unsigned(v.d), r, false, nullptr);
            input = tmp;
        }
        kernels::project<K><<<gr::vocab/4,128,0,stream>>>(input, weights.p+v.embedding,
            head.p, r, gr::vocab, false, nullptr);
    }

    void launch(const float* taps, const unsigned* token, unsigned* ids, unsigned k,
                cudaStream_t stream) {
        const unsigned d = unsigned(v.d), r = unsigned(v.rank ? v.rank : v.d);
        const float* w = weights.p;
        float *x = work.p, *norm = x+2*d, *slots = x+6*d, *q = slots+4*d;
        float *keys = q+4*d, *values = keys+6*d, *a = values+6*d, *ff = a+4*d, *tmp = ff+16*d;
        kernels::normalize<<<1,32,0,stream>>>(taps, w+v.fuse_norm, tmp, unsigned(v.taps));
        kernels::project<1><<<d/4,128,0,stream>>>(tmp, w+v.fuse, x, unsigned(v.taps), d, false, nullptr);
        kernels::normalize<<<1,32,0,stream>>>(x, w+v.target_norm, x, d);
        if (v.rank) {
            kernels::project<1><<<d/4,128,0,stream>>>(w+v.embedding, w+v.up, x+d, r, d, false, token);
        } else {
            kernels::gather<<<(d+255)/256,256,0,stream>>>(w+v.embedding, token, x+d, d);
        }
        kernels::normalize<<<1,32,0,stream>>>(x+d, w+v.anchor_norm, x+d, d);
        exec::gpu_rows::check(cudaMemcpyAsync(slots, w+v.slots, 4*d*sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream));
        for (const auto& l : layers) {
            kernels::normalize<<<4,32,0,stream>>>(slots, w+l.norm, norm, d);
            const float* p = w+l.qkv;
            kernels::project<4><<<d/4,128,0,stream>>>(norm, p, q, d, d, false, nullptr);
            kernels::project<6><<<d/4,128,0,stream>>>(x, p+v.d*d, keys, d, d, false, nullptr);
            kernels::project<6><<<d/4,128,0,stream>>>(x, p+2*v.d*d, values, d, d, false, nullptr);
            kernels::attend<<<32,32,0,stream>>>(q, keys, values, a, d);
            kernels::project<4><<<d/4,128,0,stream>>>(a, w+l.out, slots, d, d, true, nullptr);
            kernels::normalize<<<4,32,0,stream>>>(slots, w+l.ff_norm, norm, d);
            kernels::project<4><<<d,128,0,stream>>>(norm, w+l.expand, ff, d, 4*d, false, nullptr);
            kernels::activate<<<(16*d+255)/256,256,0,stream>>>(ff, 16*d);
            kernels::project<4><<<d/4,128,0,stream>>>(ff, w+l.contract, slots, 4*d, d, true, nullptr);
        }
        kernels::normalize<<<k,32,0,stream>>>(slots, w+v.final_norm, norm, d);
        // Attention always sees four slots. Only score the requested prefix,
        // streaming the vocabulary table once even for a four-token proposal.
        switch (k) {
        case 1: score<1>(norm, tmp, stream); break;
        case 2: score<2>(norm, tmp, stream); break;
        case 3: score<3>(norm, tmp, stream); break;
        case 4: score<4>(norm, tmp, stream); break;
        }
        for (unsigned j = 0; j < k; ++j) {
            auto* id = reinterpret_cast<int*>(ids+j);
            gr::detail::argmax<false><<<gr::vocab/256,256,0,stream>>>(head.p+j, id);
            gr::detail::argmax<true><<<1,256,0,stream>>>(head.p+j, id);
        }
    }
};

} // namespace strix::models::nemochonk::nano_dflash::cuda_block
