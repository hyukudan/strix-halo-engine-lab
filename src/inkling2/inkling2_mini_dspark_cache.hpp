#pragma once

#include "inkling2_mini_dspark_checkpoint.hpp"
#include "strix/session/kv_row_append.hpp"

namespace strix::inkling2 {

constexpr session::VisitCacheLayout<0> dspark_context_layout(unsigned layer, unsigned context,
                                                            unsigned trailing_rows) {
    const unsigned window = MiniDSparkCheckpoint::window(layer);
    const unsigned ring = window == 0U ? 0U : window + trailing_rows;
    return {{kKvWidth, ring}, ring == 0U ? context : ring, {}, window};
}

struct MiniDSparkCacheTraits {
    using Visit = unsigned;
    static constexpr auto schedule() { return std::array{0U, 1U, 2U}; }
    static_assert(MiniDSparkCheckpoint::layers == 3U);
    static constexpr unsigned index(Visit layer) { return layer; }
    static constexpr bool valid(Visit layer) { return layer < MiniDSparkCheckpoint::layers; }

    static constexpr session::VisitCacheLayout<0> layout(Visit layer, unsigned context, unsigned) {
        // The fused device attention appends the whole draft block before it reads the committed window.
        return dspark_context_layout(layer, context, MiniDSparkCheckpoint::block);
    }
};

using MiniDSparkCachePlan = session::VisitCachePlan<MiniDSparkCacheTraits>;

}  // namespace strix::inkling2
