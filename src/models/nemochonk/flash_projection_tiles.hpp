#pragma once

#include <cstddef>

namespace strix::nemochonk::flash_fast {

constexpr bool batch_q8_projection(unsigned batch, unsigned cols, unsigned rows) {
    return batch > 1 && cols != 0 && cols % 32 == 0 && rows != 0;
}

struct ProjectionTile {
    unsigned first;

    float *at(float *base, unsigned stride) const {
        return base + std::size_t(first) * stride;
    }
};

// GDP6 and ATTN4 write every row of their specialization. Never pad a tail
// or use the graph slot index to decide how many rows to launch.
template <class Launch>
bool dispatch_flash_tiles(unsigned batch, Launch launch) {
    switch (batch) {
    case 2: launch.template operator()<2>({0}); break;
    case 3: launch.template operator()<3>({0}); break;
    case 4: launch.template operator()<4>({0}); break;
    case 6: launch.template operator()<6>({0}); break;
    case 8: launch.template operator()<8>({0}); break;
    case 16:
        launch.template operator()<8>({0});
        launch.template operator()<8>({8});
        break;
    default: return false;
    }
    return true;
}

} // namespace strix::nemochonk::flash_fast
