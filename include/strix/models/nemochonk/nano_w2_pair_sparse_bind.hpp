#pragma once

#include <strix/moe/w2_pair_binding.hpp>
#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <strix/cuda/core/moe_w2_pair_sparse.cuh>
#endif

namespace strix::nemochonk::nano_w2_pair_sparse {

inline constexpr unsigned H = 4096, D = 768, E = 512, top_k = 10, moe_layers = 28;
using Binding = moe::W2PairBinding<H, D, E, moe_layers>;
using LayerView = Binding::LayerView;
inline constexpr auto blocks = Binding::blocks;
inline constexpr auto exponent_bytes = Binding::exponent_bytes;
inline constexpr auto code_bytes = Binding::code_bytes;
inline constexpr auto expert_bytes = Binding::expert_bytes;

[[nodiscard]] constexpr std::size_t memory_budget_bytes(unsigned layers = moe_layers,
                                                        unsigned experts = E) {
    return Binding::memory_budget_bytes(layers, experts);
}

[[nodiscard]] inline bool enabled() { return Binding::enabled(); }

[[nodiscard]] inline moe::W2PairPlanes pack_layer_w2_pair_sparse(
    std::span<const std::uint8_t> b17, unsigned experts = E) {
    return Binding::pack_layer_w2_pair_sparse(b17, experts);
}

constexpr bool single_row(unsigned rows, unsigned routes) { return rows == 1 && routes == top_k; }

constexpr bool compact_decode(unsigned rows, unsigned routes, unsigned experts, unsigned latent) {
    return single_row(rows, routes) && experts == E && latent == D;
}

struct ReplacementRoute {
    unsigned concurrency, ep_world;
    bool single_prompt, serving, tensor_parallel, speculative, soa;
    constexpr bool eligible() const {
        return concurrency == 1 && ep_world == 1 && single_prompt && !serving &&
               !tensor_parallel && !speculative && !soa;
    }
};

// GGUF down consumes H activations and emits D latent values. The resident
// layout is [expert][D][H/32], unlike the prepacked single-expert view below.
#if defined(__HIPCC__) || defined(__CUDACC__)
template<class Stream, class Status>
inline bool try_launch_routed(const std::uint8_t* weights, unsigned experts,
                              const unsigned* ids, unsigned slots, const float* x, float* y,
                              Stream stream, Status& status) {
    if (!weights || !experts || experts > E) return false;
    const auto* scales = weights + experts * code_bytes;
#if defined(__HIPCC__)
    return moe::try_launch_w2_pair_sparse<1, true>(weights, scales, x, y, H, D, 0,
                                                   stream, status, 12, ids, slots);
#else
    return moe::cuda::try_launch_w2_pair_sparse<1, true>(weights, scales, x, y, H, D,
                                                         stream, status, 12, ids, slots);
#endif
}
#endif
#if defined(__HIPCC__)
// False allows fallback. After submission the caller must check status.
template<unsigned M>
inline bool try_launch(LayerView device, unsigned index, const float* x, float* y,
                       std::size_t available_lds, hipStream_t stream, hipError_t& status) {
    return Binding::try_launch<M>(device, index, x, y, available_lds, stream, status);
}
#endif

} // namespace strix::nemochonk::nano_w2_pair_sparse
