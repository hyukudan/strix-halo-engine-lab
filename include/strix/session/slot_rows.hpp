#pragma once

#include <cstdint>

namespace strix::session {

struct SlotRows {
    std::uint32_t slot = 0;
    std::uint32_t rows = 1;
};

}  // namespace strix::session
