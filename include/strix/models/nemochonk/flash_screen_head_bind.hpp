#pragma once

#include "strix/core/screen_head_iu4_bind.hpp"
#include "strix/core/screen_head_rot.hpp"
#include "strix/model_data/nemochonk_flash_422b.hpp"

#include <string_view>

namespace strix::nemochonk {

struct FlashScreenHead {
    static constexpr unsigned vocab = 262144, width = 5632;
    static_assert(vocab == model_data::nemochonk_flash_422b::params::vocab_size &&
                  width == model_data::nemochonk_flash_422b::params::dim);
    static constexpr std::size_t code_bytes = vocab * (width / 2);
    static constexpr std::size_t scale_count = vocab * (width / 64);
    static constexpr std::size_t prefix_bytes =
        vocab * sizeof(core::screen_head_iu4::Plane<core::screen_head_iu4::prefix>);
    using Binding = core::screen_head_iu4::BindingFor<width>;

    using Shard = core::screen_head_iu4::Shard;

    // Rotated-sign statistical screening geometry (W13-184/189 common Config<W, R, P>).
    // Full vocab (world=1) and 2-way vocab shard (world=2, 131072 rows/rank).
    static constexpr unsigned rot_prefix = core::screen_head_rot::default_prefix_bits(width);
    static_assert(rot_prefix == 2048U);
    static_assert(core::screen_head_rot::admits_tiled_iu4_shape(width, vocab, rot_prefix));
    static_assert(core::screen_head_rot::admits_tiled_iu4_shape(width, vocab / 2U, rot_prefix));
    using RotConfig = core::screen_head_rot::Config<width, vocab, rot_prefix>;
    using RotShard2Config = core::screen_head_rot::Config<width, vocab / 2U, rot_prefix>;
    using RotSplit = core::screen_head_rot::Split<rot_prefix, width, vocab>;
    using RotShard2Split = core::screen_head_rot::Split<rot_prefix, width, vocab / 2U>;
    static constexpr std::size_t rot_prefix_bytes =
        std::size_t(vocab) * RotSplit::first * sizeof(unsigned);
    static constexpr std::size_t rot_shard2_prefix_bytes =
        std::size_t(vocab / 2U) * RotShard2Split::first * sizeof(unsigned);
    static constexpr std::size_t rot_sign_bytes =
        std::size_t(vocab) * RotConfig::words * sizeof(unsigned);

    static constexpr bool admits_device(bool quick, unsigned world, unsigned offset, unsigned rows,
                                         unsigned cols, std::size_t bytes) {
        return quick && Shard{offset, rows}.admits(vocab, world) && cols == width &&
               bytes == Shard{offset, rows}.code_bytes(cols) +
                            Shard{offset, rows}.scale_count(cols) * sizeof(std::uint16_t);
    }

    static constexpr bool admits_rotation(std::string_view profile, unsigned concurrency,
                                          unsigned world, unsigned offset, unsigned rows,
                                          unsigned cols, std::size_t bytes, bool iu4,
                                          bool external, unsigned drafts = 0) noexcept {
        return profile == "turbo" && concurrency == 1U && iu4 && !external && drafts <= 1U &&
               admits_device(true, world, offset, rows, cols, bytes);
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
