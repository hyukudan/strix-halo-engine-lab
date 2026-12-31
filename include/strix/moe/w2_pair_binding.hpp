#pragma once

#include <strix/hip/core/moe_w2_pair_sparse.cuh>

namespace strix::moe {

template<unsigned Width, unsigned Mid, unsigned Experts, unsigned Layers>
struct W2PairBinding {
    static_assert(Mid && Mid % kMxfp4BlockElements == 0 && Width && Experts && Layers);
    static constexpr std::size_t blocks = Mid / moe::kMxfp4BlockElements;
    static constexpr auto exponent_bytes = Width * blocks;
    static constexpr auto code_bytes = exponent_bytes * moe::kMxfp4CodeBytesPerBlock;
    static constexpr auto expert_bytes = code_bytes + exponent_bytes;

    // Resident plane payload only. Routing selects top_k experts but all Experts are resident.
    [[nodiscard]] static constexpr std::size_t memory_budget_bytes(
        unsigned layers = Layers, unsigned experts = Experts) {
        if (layers > Layers || experts > Experts)
            throw std::invalid_argument("W2 budget exceeds model dimensions");
        return layers * experts * expert_bytes;
    }

    [[nodiscard]] static constexpr bool enabled(W2PairPolicy policy) { return policy.enabled; }

    // Expert-major B17 in, two contiguous expert-major planes out. Pass an explicit
    // expert count for a shard. Disabled bindings retain the incumbent without packing.
    [[nodiscard]] static moe::W2PairPlanes pack_layer_w2_pair_sparse(
        W2PairPolicy policy, std::span<const std::uint8_t> b17, unsigned experts = Experts) {
        if (!enabled(policy)) return {};
        if (!experts || b17.size() != memory_budget_bytes(1, experts))
            throw std::invalid_argument("W2 layer B17 size mismatch");
        moe::W2PairPlanes layer;
        layer.codes.reserve(experts * code_bytes);
        layer.exponents.reserve(experts * exponent_bytes);
        for (unsigned e = 0; e < experts; ++e) {
            const auto p = moe::pack_w2_pairs(b17.subspan(e * expert_bytes, expert_bytes), Width, Mid);
            layer.codes.insert(layer.codes.end(), p.codes.begin(), p.codes.end());
            layer.exponents.insert(layer.exponents.end(), p.exponents.begin(), p.exponents.end());
        }
        return layer;
    }

    // Host or device plane bases. Expert indices are local to the packed shard.
    struct LayerView {
        const std::uint8_t* codes{};
        const std::uint8_t* exponents{};
        unsigned experts{};

        [[nodiscard]] LayerView expert(unsigned index) const {
            if (!codes || !exponents || experts > Experts || index >= experts) return {};
            return {codes + index * code_bytes, exponents + index * exponent_bytes, 1};
        }
    };

#if defined(__HIPCC__)
    // False allows fallback. After submission the caller must check status.
    template<unsigned M>
    static bool try_launch(W2PairPolicy policy, LayerView device, unsigned index, const float* x, float* y,
                           std::size_t available_lds, hipStream_t stream, hipError_t& status) {
        const auto p = device.expert(index);
        return moe::try_launch_w2_pair_sparse<M>(policy, p.codes, p.exponents, x, y, Mid, Width,
                                                 available_lds, stream, status);
    }
#endif
};

} // namespace strix::moe
