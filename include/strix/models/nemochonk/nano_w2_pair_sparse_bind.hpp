#pragma once

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <strix/cuda/core/moe_w2_pair_sparse.cuh>
#else
#include <strix/hip/core/moe_w2_pair_sparse.cuh>
#endif

namespace strix::nemochonk::nano_w2_pair_sparse {

inline constexpr unsigned H = 4096, D = 768, E = 512, top_k = 10, moe_layers = 28;
inline constexpr auto blocks = D / moe::kMxfp4BlockElements;
inline constexpr auto exponent_bytes = H * blocks;
inline constexpr auto code_bytes = exponent_bytes * moe::kMxfp4CodeBytesPerBlock;
inline constexpr auto expert_bytes = code_bytes + exponent_bytes;

// Resident plane payload only. Routing selects top_k experts but all E are resident.
[[nodiscard]] constexpr std::size_t memory_budget_bytes(unsigned layers = moe_layers,
                                                        unsigned experts = E) {
    if (layers > moe_layers || experts > E)
        throw std::invalid_argument("Nano W2 budget exceeds model dimensions");
    return layers * experts * expert_bytes;
}

[[nodiscard]] inline bool enabled() { return moe::use_w2_pair_sparse(); }

// Expert-major B17 in, two contiguous expert-major planes out. Pass an explicit
// expert count for a shard. Disabled bindings retain the incumbent without packing.
[[nodiscard]] inline moe::W2PairPlanes pack_layer_w2_pair_sparse(
    std::span<const std::uint8_t> b17, unsigned experts = E) {
    if (!enabled()) return {};
    if (!experts || b17.size() != memory_budget_bytes(1, experts))
        throw std::invalid_argument("Nano W2 layer B17 size mismatch");
    moe::W2PairPlanes layer;
    layer.codes.reserve(experts * code_bytes);
    layer.exponents.reserve(experts * exponent_bytes);
    for (unsigned e = 0; e < experts; ++e) {
        const auto p = moe::pack_w2_pairs(b17.subspan(e * expert_bytes, expert_bytes), H, D);
        layer.codes.insert(layer.codes.end(), p.codes.begin(), p.codes.end());
        layer.exponents.insert(layer.exponents.end(), p.exponents.begin(), p.exponents.end());
    }
    return layer;
}

// GGUF down consumes H activations and emits D latent values. The resident
// layout is [expert][D][H/32], unlike the prepacked single-expert view below.
#if defined(__HIPCC__) || defined(__CUDACC__)
template<class Stream, class Status>
inline bool try_launch_routed(const std::uint8_t* weights, bool soa, unsigned experts,
                              const unsigned* ids, unsigned slots, const float* x, float* y,
                              Stream stream, Status& status) {
    if (!weights || !experts || experts > E) return false;
    const auto* scales = soa ? weights + experts * code_bytes : nullptr;
#if defined(__HIPCC__)
    return moe::try_launch_w2_pair_sparse<1, true>(weights, scales, x, y, H, D, 0,
                                                   stream, status, 12, ids, slots);
#else
    return moe::cuda::try_launch_w2_pair_sparse<1, true>(weights, scales, x, y, H, D,
                                                         stream, status, 12, ids, slots);
#endif
}
#endif

// Host or device plane bases. Expert indices are local to the packed shard.
struct LayerView {
    const std::uint8_t* codes{};
    const std::uint8_t* exponents{};
    unsigned experts{};

    [[nodiscard]] LayerView expert(unsigned index) const {
        if (!codes || !exponents || experts > E || index >= experts) return {};
        return {codes + index * code_bytes, exponents + index * exponent_bytes, 1};
    }
};

#if defined(__HIPCC__)
// False allows fallback. After submission the caller must check status.
template<unsigned M>
inline bool try_launch(LayerView device, unsigned index, const float* x, float* y,
                       std::size_t available_lds, hipStream_t stream, hipError_t& status) {
    const auto p = device.expert(index);
    return moe::try_launch_w2_pair_sparse<M>(p.codes, p.exponents, x, y, D, H,
                                             available_lds, stream, status);
}
#endif

} // namespace strix::nemochonk::nano_w2_pair_sparse
