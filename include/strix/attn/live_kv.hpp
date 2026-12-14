#pragma once

#include "strix/attn/cache_rows.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace strix::attn {

// The occupied physical prefix is contiguous until wrap, then the whole
// ring is live. Hash rows in logical position order in both cases.
struct LiveKvRows {
    cache_rows::Rows layout;
    std::uint64_t frontier;

    [[nodiscard]] std::uint64_t slots() const noexcept {
        return layout.ring ? std::min<std::uint64_t>(layout.ring, frontier) : frontier;
    }

    template<class Hash>
    void hash(Hash& digest, std::span<const std::uint64_t> tags,
              std::span<const float> keys, std::span<const float> values) const {
        if (!layout.width || tags.size() != slots() || keys.size() != values.size() ||
            keys.size() % layout.width || keys.size() / layout.width != tags.size())
            throw std::invalid_argument("invalid live KV digest layout");
        for (auto position = frontier - slots(); position < frontier; ++position) {
            const auto slot = static_cast<std::size_t>(cache_rows::slot(layout, position));
            if (tags[slot] != position) throw std::runtime_error("committed device KV tag missing");
            const auto offset = slot * layout.width;
            digest.update(std::as_bytes(tags.subspan(slot, 1)));
            digest.update(std::as_bytes(keys.subspan(offset, layout.width)));
            digest.update(std::as_bytes(values.subspan(offset, layout.width)));
        }
    }
};

}  // namespace strix::attn
