#pragma once

#include <strix/moe/w2_pair_binding.hpp>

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

#if defined(__HIPCC__)
// False allows fallback. After submission the caller must check status.
template<unsigned M>
inline bool try_launch(LayerView device, unsigned index, const float* x, float* y,
                       std::size_t available_lds, hipStream_t stream, hipError_t& status) {
    return Binding::try_launch<M>(device, index, x, y, available_lds, stream, status);
}
#endif

} // namespace strix::nemochonk::nano_w2_pair_sparse
