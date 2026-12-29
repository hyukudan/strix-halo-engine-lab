#pragma once

#include "strix/core/screen_head_iu4_bind.hpp"

#include <bit>
#include <ostream>
#include <string_view>

namespace strix::nemochonk {

struct NanoScreenHead {
    static constexpr std::size_t vocab = 262144;
    static constexpr std::size_t width = core::screen_head_iu4::width;
    static_assert(width == 3072 && core::screen_head_iu4::max_rows == 8);
    static constexpr std::size_t code_bytes = vocab * (width / 2);
    static constexpr std::size_t scale_count = vocab * (width / 64);
    static constexpr std::size_t prefix_bytes =
        vocab * sizeof(core::screen_head_iu4::Plane<core::screen_head_iu4::prefix>);

    // The mask certifies the single-row HIP FP32 scorer only. Batched
    // TURBO may quantize the query itself, and CUDA can use half2.
    static constexpr bool admits_mask(unsigned concurrency, bool hip) {
        return hip && concurrency == 1;
    }

    static constexpr bool admits_rotation(std::string_view profile, unsigned concurrency,
                                          bool iu4, bool external, unsigned drafts = 0) {
        return profile == "turbo" && concurrency == 1 && iu4 && !external && drafts <= 1;
    }

    // Borrow immutable host IU4_G64_SOA output.weight planes (signed low
    // nibble first, FP16 scale bits). Keep both alive across all T=1..8
    // calls on the returned index. Scores use the host binary64 reference.
    [[nodiscard]] static core::screen_head_iu4::Binding bind(
        std::span<const std::uint8_t> codes, std::span<const std::uint16_t> scales) {
        if (codes.size() != code_bytes || scales.size() != scale_count)
            throw std::invalid_argument("Nano expects IU4_G64_SOA output.weight [262144,3072]");
        return core::screen_head_iu4::Binding(codes, scales);
    }

    // Append post-normalization rows at the current binary stream position.
    // screen_head_iu4_recall_check reads hidden.f32 without framing or padding.
    static void dump_hidden(std::ostream& out, std::span<const float> hidden) {
        static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 &&
                      std::numeric_limits<float>::is_iec559);
        if (hidden.empty() || hidden.size() % width)
            throw std::invalid_argument("Nano hidden dump requires complete 3072-wide rows");
        for (float value : hidden)
            if (!std::isfinite(value)) throw std::invalid_argument("nonfinite Nano hidden state");
        while (!hidden.empty()) {
            if (!out.write(reinterpret_cast<const char*>(hidden.data()), width * sizeof(float)))
                throw std::ios_base::failure("Nano hidden dump write failed");
            hidden = hidden.subspan(width);
        }
    }
};

} // namespace strix::nemochonk
