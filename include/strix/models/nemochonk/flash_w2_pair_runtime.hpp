#pragma once

#include <strix/env_flags.hpp>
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

// Token-major, device-selected global IDs. The view holds contiguous local
// experts in each plane. Downstream reduction consumes already weighted slots.
inline bool admit_shard(Binding::LayerView p, unsigned first, unsigned slots) {
    return envcfg::flash_w2_pair_sparse() && slots == top_k && first < E &&
           p.experts && p.experts <= E - first && p.codes && p.exponents;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
template<unsigned Rows = 1, class Stream, class Status>
[[nodiscard]] inline bool try_launch_routed(Binding::LayerView p, unsigned first,
                                            const unsigned* ids, unsigned slots,
                                            const float* x, float* y, const float* weights,
                                            float accum_scale, Stream stream, Status& status) {
    if (!moe::w2_pair_slots(Rows, slots) || !admit_shard(p, first, slots)) return false;
    const moe::W2PairShard shard{first, p.experts, weights, accum_scale};
#if defined(__HIPCC__)
    return moe::try_launch_w2_pair_sparse<Rows, true>({true}, p.codes, p.exponents, x, y, H, D, 0,
                                                   stream, status, 12, ids, slots, shard);
#else
    if constexpr (Rows != 1) return false;
    return moe::cuda::try_launch_w2_pair_sparse<1, true>({true}, p.codes, p.exponents, x, y, H, D,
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

    unsigned count_ = 0;

    // Read one local W2 at a time so temporary host storage is independent of shard size.
    template<class Read>
    bool upload(unsigned first, unsigned count, Read read) {
        try {
            const auto bytes = count * Binding::expert_bytes;
            std::uint8_t* p = nullptr;
#if defined(__HIPCC__)
            if (hipMalloc(reinterpret_cast<void**>(&p), bytes) != hipSuccess) {
                (void)hipGetLastError();
                return false;
            }
#elif defined(__CUDACC__)
            if (cudaMalloc(reinterpret_cast<void**>(&p), bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
#else
            p = new std::uint8_t[bytes];
#endif
            decltype(storage_) pending(p);
            for (unsigned i = 0; i < count; ++i) {
                const auto planes = pack_planar(read(i));
                if (planes.codes.empty()) return false;
                auto* codes = p + i * Binding::code_bytes;
                auto* exps = p + count * Binding::code_bytes + i * Binding::exponent_bytes;
#if defined(__HIPCC__)
                if (hipMemcpy(codes, planes.codes.data(), Binding::code_bytes, hipMemcpyHostToDevice) != hipSuccess ||
                    hipMemcpy(exps, planes.exponents.data(), Binding::exponent_bytes, hipMemcpyHostToDevice) != hipSuccess)
                    return false;
#elif defined(__CUDACC__)
                if (cudaMemcpy(codes, planes.codes.data(), Binding::code_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(exps, planes.exponents.data(), Binding::exponent_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                    return false;
#else
                std::copy(planes.codes.begin(), planes.codes.end(), codes);
                std::copy(planes.exponents.begin(), planes.exponents.end(), exps);
#endif
            }
            storage_ = std::move(pending);
            expert_ = first;
            count_ = count;
            return true;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

public:
    void free() noexcept {
        storage_.reset();
        expert_ = E;
        count_ = 0;
    }

    [[nodiscard]] bool prepare(unsigned expert, std::span<const std::uint8_t> planar) {
        free();
        return envcfg::flash_w2_pair_sparse() && expert < E && planar.size() == Binding::expert_bytes &&
               upload(expert, 1, [planar](unsigned) { return planar; });
    }

    // Resident planar experts contain W1 then W2, both with the same byte count.
    [[nodiscard]] bool prepare_shard(unsigned first, unsigned count, std::size_t stride,
                                     const std::uint8_t* resident) {
        free();
        if (!envcfg::flash_w2_pair_sparse() || !resident || first >= E || !count ||
            count > E - first || stride != 2 * Binding::expert_bytes) return false;
#if defined(__HIPCC__) || defined(__CUDACC__)
        std::vector<std::uint8_t> staging;
#endif
        return upload(first, count, [&](unsigned i) -> std::span<const std::uint8_t> {
            const auto* src = resident + i * stride + Binding::expert_bytes;
#if defined(__HIPCC__) || defined(__CUDACC__)
            staging.resize(Binding::expert_bytes);
#if defined(__HIPCC__)
            if (hipMemcpy(staging.data(), src, staging.size(), hipMemcpyDeviceToHost) != hipSuccess) return {};
#else
            if (cudaMemcpy(staging.data(), src, staging.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return {};
#endif
            return staging;
#else
            return {src, Binding::expert_bytes};
#endif
        });
    }

    [[nodiscard]] Binding::LayerView view(unsigned rows, unsigned first) const {
        if (!moe::w2_pair_slots(rows, top_k) || !storage_ || first != expert_ || !envcfg::flash_w2_pair_sparse())
            return {};
        return {storage_.get(), storage_.get() + count_ * Binding::code_bytes, count_};
    }

    // Only host-selected experts with unweighted output. The shared routed
    // launcher above handles device IDs. Never replay after submission, even on error.
#if defined(__HIPCC__) || defined(__CUDACC__)
    template<class Stream, class Status>
    [[nodiscard]] bool try_launch(unsigned rows, unsigned expert, const float* x, float* y,
                                  Stream stream, Status& status) const {
        const auto p = view(rows, expert);
        if (rows != 1 || p.experts != 1 || !p.codes || !x || !y) return false;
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
