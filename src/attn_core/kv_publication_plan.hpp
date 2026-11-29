#pragma once

#include <cstdint>

namespace strix::attn_core::kv_publication {

struct Publication {
    float* k = nullptr;
    float* v = nullptr;
    std::uint64_t* tags = nullptr;
    const float* overlay_k = nullptr;
    const float* overlay_v = nullptr;
    std::uint32_t slots = 0, width = 0;
    bool global = false;
};
// How a commit copies overlay rows into the caches: `ordered` = one block per producer walking the rows in position
// order; `grid` = one block per (row, producer). Both leave the same bytes and tags.
enum class PublishOrder : std::uint8_t { ordered, grid };

}  // namespace strix::attn_core::kv_publication
