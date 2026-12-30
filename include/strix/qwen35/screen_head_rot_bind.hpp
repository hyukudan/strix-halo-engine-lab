#pragma once

// Opt-in rotated-sign statistical LM-head screening binding for Qwen3.5 (Qwen3.8-27B IU4).
// Statistical exclusion only (TURBO class, default OFF until calibrated sigma & quality gate pass).
#include "strix/core/screen_head_rot.hpp"
#include "strix/env_flags.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace strix::qwen35 {

struct Qwen35RotHead {
    static constexpr unsigned width = model::narrow<unsigned>(model_data::qwen3_8_27b::dims::hidden);
    static constexpr unsigned vocab = model::narrow<unsigned>(model_data::qwen3_8_27b::dims::vocab);
    static constexpr unsigned prefix = core::screen_head_rot::default_prefix_bits(width);
    static constexpr unsigned iu4_fmt = gguf::type_strix_iu4_g64;

    static_assert(width == 5120U && vocab == 248320U && prefix == 2048U);
    static_assert(core::screen_head_rot::admits_tiled_iu4_shape(width, vocab, prefix));

    using Config = core::screen_head_rot::Config<width, vocab, prefix>;
    using Split = core::screen_head_rot::Split<prefix, width, vocab>;

    static constexpr std::size_t code_bytes = std::size_t(vocab) * (width / 2U);
    static constexpr std::size_t scale_count = std::size_t(vocab) * (width / 64U);
    static constexpr std::size_t head_bytes = code_bytes + scale_count * sizeof(std::uint16_t);
    static constexpr std::size_t prefix_scan_bytes = std::size_t(vocab) * Split::first * sizeof(unsigned);
    static constexpr std::size_t sign_index_bytes = std::size_t(vocab) * Config::words * sizeof(unsigned);

    // Statistical TURBO path: gfx1151 wave32 only until calibrated on other targets.
    static constexpr bool admits_arch(std::string_view gcn_arch, int warp_size) noexcept {
        return warp_size == 32 && gcn_arch.starts_with("gfx1151");
    }

    static constexpr bool admits_device(bool opted_in, bool full_head_owner, bool tp_active,
                                        unsigned head_fmt, unsigned hidden, unsigned rows,
                                        std::size_t bytes, std::string_view gcn_arch,
                                        int warp_size) noexcept {
        return opted_in && full_head_owner && !tp_active && head_fmt == iu4_fmt &&
               hidden == width && rows == vocab && bytes == head_bytes &&
               admits_arch(gcn_arch, warp_size);
    }

    // Opt-in toggle (default OFF until calibrated sigma & quality gate pass).
    [[nodiscard]] static bool enabled() {
        return envcfg::flag("STRIX_QWEN_SCREEN_HEAD_ROT", false);
    }

    // Conservative default sigma (9.42) until Qwen3.5 checkpoint calibration completes.
    [[nodiscard]] static float configured_sigma() {
        return static_cast<float>(envcfg::number("STRIX_QWEN_SCREEN_HEAD_ROT_SIGMA", 9.42L, 6.0L, 12.0L));
    }
};

} // namespace strix::qwen35
