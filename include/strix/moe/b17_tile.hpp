#pragma once

namespace strix::moe {

enum class B17Tile { baseline, var16, bm32, bk64 };

struct B17TileOptions {
    bool bm32;
    bool bk64;

    constexpr B17Tile select(bool has_queue, unsigned latent, unsigned inter) const noexcept {
        if (has_queue) return B17Tile::var16;
        if (bm32) return B17Tile::bm32;
        if (bk64 && latent % 64U == 0 && inter % 64U == 0) return B17Tile::bk64;
        return B17Tile::baseline;
    }
};

}  // namespace strix::moe
