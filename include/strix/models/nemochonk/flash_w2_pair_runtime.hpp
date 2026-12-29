#pragma once

#include <strix/models/nemochonk/flash_w2_pair_sparse_bind.hpp>
#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <strix/cuda/core/moe_w2_pair_sparse.cuh>
#endif
#include <memory>

namespace strix::nemochonk::flash_w2_pair_sparse {

// One local expert. Flash planar bytes contain adjacent nibbles, whereas
// the shared pair packer consumes split halves. Input excludes W1 and padding.
inline moe::W2PairPlanes pack_planar(std::span<const std::uint8_t> w2) {
    if (w2.size() != Binding::expert_bytes) return {};
    std::vector<std::uint8_t> b17(w2.size());
    for (std::size_t b = 0; b < Binding::exponent_bytes; ++b) {
        auto* dst = b17.data() + b * 17;
        dst[0] = w2[Binding::code_bytes + b];
        if (dst[0] == 255) return {};
        const auto* src = w2.data() + b * 16;
        for (unsigned j = 0; j < 8; ++j) {
            dst[1 + 2*j] = std::uint8_t((src[j] & 15U) | (src[j+8] << 4));
            dst[2 + 2*j] = std::uint8_t((src[j] >> 4) | (src[j+8] & 0xf0U));
        }
    }
    return moe::pack_w2_pairs(b17, D, H);
}

// One token, device-selected global IDs. The view holds contiguous local
// experts in each plane. Downstream reduction consumes already weighted slots.
inline bool admit_shard(Binding::LayerView p, unsigned first, unsigned slots) {
    return envcfg::flash_w2_pair_sparse() && slots == top_k && first < E &&
           p.experts && p.experts <= E - first && p.codes && p.exponents;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
template<class Stream, class Status>
[[nodiscard]] inline bool try_launch_routed(Binding::LayerView p, unsigned first,
                                            const unsigned* ids, unsigned slots,
                                            const float* x, float* y, const float* weights,
                                            float accum_scale, Stream stream, Status& status) {
    if (!admit_shard(p, first, slots)) return false;
    const moe::W2PairShard shard{first, p.experts, weights, accum_scale};
#if defined(__HIPCC__)
    return moe::try_launch_w2_pair_sparse<1, true>(p.codes, p.exponents, x, y, H, D, 0,
                                                   stream, status, 12, ids, slots, shard);
#else
    return moe::cuda::try_launch_w2_pair_sparse<1, true>(p.codes, p.exponents, x, y, H, D,
                                                         stream, status, 12, ids, slots, shard);
#endif
}
#endif

// Prepare outside capture and release only after consumers finish on the
// owning device. Host builds keep the same contiguous layout for reference.
class Runtime {
    struct Release {
        void operator()(std::uint8_t* p) const noexcept {
#if defined(__HIPCC__)
            (void)hipFree(p);
#elif defined(__CUDACC__)
            (void)cudaFree(p);
#else
            delete[] p;
#endif
        }
    };
    std::unique_ptr<std::uint8_t, Release> storage_;
    unsigned expert_ = E;

public:
    void free() noexcept {
        storage_.reset();
        expert_ = E;
    }

    [[nodiscard]] bool prepare(unsigned expert, std::span<const std::uint8_t> planar) {
        free();
        if (!envcfg::flash_w2_pair_sparse() || expert >= E) return false;
        try {
            auto planes = pack_planar(planar);
            if (planes.codes.empty()) return false;
            std::uint8_t* p = nullptr;
#if defined(__HIPCC__)
            if (hipMalloc(reinterpret_cast<void**>(&p), Binding::expert_bytes) != hipSuccess)
                return false;
            storage_.reset(p);
            if (hipMemcpy(p, planes.codes.data(), Binding::code_bytes, hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(p + Binding::code_bytes, planes.exponents.data(), Binding::exponent_bytes,
                          hipMemcpyHostToDevice) != hipSuccess) {
                free();
                return false;
            }
#elif defined(__CUDACC__)
            if (cudaMalloc(reinterpret_cast<void**>(&p), Binding::expert_bytes) != cudaSuccess)
                return false;
            storage_.reset(p);
            if (cudaMemcpy(p, planes.codes.data(), Binding::code_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(p + Binding::code_bytes, planes.exponents.data(), Binding::exponent_bytes,
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                free();
                return false;
            }
#else
            p = new std::uint8_t[Binding::expert_bytes];
            storage_.reset(p);
            std::copy(planes.codes.begin(), planes.codes.end(), p);
            std::copy(planes.exponents.begin(), planes.exponents.end(), p + Binding::code_bytes);
#endif
            expert_ = expert;
            return true;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    [[nodiscard]] Binding::LayerView view(unsigned rows, unsigned expert) const {
        if (rows != 1 || !storage_ || expert != expert_ || !envcfg::flash_w2_pair_sparse())
            return {};
        return {storage_.get(), storage_.get() + Binding::code_bytes, 1};
    }

    // Only host-selected experts with unweighted output. The shared routed
    // launcher above handles device IDs. Never replay after submission, even on error.
#if defined(__HIPCC__) || defined(__CUDACC__)
    template<class Stream, class Status>
    [[nodiscard]] bool try_launch(unsigned rows, unsigned expert, const float* x, float* y,
                                  Stream stream, Status& status) const {
        const auto p = view(rows, expert);
        if (!p.codes || !x || !y) return false;
        constexpr unsigned threads = 128;
        constexpr unsigned grid = (D + threads - 1) / threads;
#if defined(__HIPCC__)
        moe::w2_pair_sparse_kernel<1><<<grid, threads, Binding::blocks * sizeof(unsigned), stream>>>(
            p.codes, p.exponents, x, y, H, D);
        status = hipGetLastError();
#else
        moe::cuda::w2_pair_sparse_kernel<1><<<grid, threads, 0, stream>>>(
            p.codes, p.exponents, x, y, H, D);
        status = cudaGetLastError();
#endif
        return true;
    }
#endif
};

} // namespace strix::nemochonk::flash_w2_pair_sparse
