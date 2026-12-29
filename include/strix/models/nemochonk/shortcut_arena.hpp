#pragma once

#include <cstdint>

namespace strix::nemochonk {

// Separate projection staging and routed intermediates for one decode/verify slot.
template<unsigned Dim, unsigned Experts, unsigned TopK, unsigned Hidden, unsigned Latent>
struct alignas(256) ShortcutArena {
    static constexpr unsigned rows = 4;
    static constexpr unsigned picks = rows * TopK;
    alignas(256) std::uint16_t x16[rows * Dim];
    alignas(256) float logits[rows * Experts];
    alignas(256) float latent[rows * Latent];
    alignas(256) unsigned ids[picks];
    alignas(256) float weights[picks];
    alignas(256) float act[picks * Hidden];
    alignas(256) float slots[picks * Latent];
    alignas(256) float mixed[rows * Latent];
    alignas(256) float up[rows * Dim];
};

} // namespace strix::nemochonk
