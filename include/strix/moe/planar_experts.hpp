#pragma once
#include "strix/moe/latent_bottleneck.hpp"
namespace strix::moe::latent {
// Non-owning views in numeric router order. Each matrix has its own adjacent scale plane.
inline std::vector<Expert> planar_experts(Contract c, Bytes data) {
    const auto n = std::size_t(c.hidden) * c.latent;
    if (!n || !c.experts || c.latent % 32 || c.hidden % 32 || n / 32 > SIZE_MAX / 34 / c.experts ||
        data.size() != n / 32 * 34 * c.experts)
        throw std::invalid_argument("planar expert block");
    auto next = [&]() {
        Matrix matrix{data.first(n / 2), data.subspan(n / 2, n / 32)};
        data = data.subspan(n / 32 * 17);
        return matrix;
    };
    std::vector<Expert> out(c.experts);
    for (auto &e : out)
        e = {next(), next()};
    return out;
}
} // namespace strix::moe::latent
