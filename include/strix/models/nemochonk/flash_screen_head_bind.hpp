#pragma once

#include "strix/core/screen_head_iu4_bind.hpp"

namespace strix::nemochonk {

struct FlashScreenHead {
    static constexpr unsigned vocab = 262144, width = 5632;
    static constexpr std::size_t code_bytes = vocab * (width / 2);
    static constexpr std::size_t scale_count = vocab * (width / 64);
    static constexpr std::size_t prefix_bytes =
        vocab * sizeof(core::screen_head_iu4::Plane<core::screen_head_iu4::prefix>);
    using Binding = core::screen_head_iu4::BindingFor<width>;

    using Shard = core::screen_head_iu4::Shard;

    static constexpr bool admits_device(bool quick, unsigned world, unsigned offset, unsigned rows,
                                         unsigned cols, std::size_t bytes) {
        return quick && Shard{offset, rows}.admits(vocab, world) && cols == width &&
               bytes == Shard{offset, rows}.code_bytes(cols) +
                            Shard{offset, rows}.scale_count(cols) * sizeof(std::uint16_t);
    }

    // Both immutable host planes must outlive the returned index.
    [[nodiscard]] static Binding bind(std::span<const std::uint8_t> codes,
                                      std::span<const std::uint16_t> scales) {
        if (codes.size() != code_bytes || scales.size() != scale_count)
            throw std::invalid_argument("Flash expects IU4_G64_SOA output.weight [262144,5632]");
        return Binding(codes, scales);
    }
};

} // namespace strix::nemochonk
