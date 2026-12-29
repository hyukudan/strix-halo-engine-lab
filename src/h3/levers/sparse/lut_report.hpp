#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strix::h3::levers::sparse {
struct LutReport {
    std::uint32_t entries, dense_tiles;
    unsigned long long union_sum, parts_sum;
};

inline void check_lut_errors(unsigned errors) {
    if (errors) throw std::runtime_error("h3 sparse: " + std::to_string(errors) + " LUT contract violations");
}
}  // namespace strix::h3::levers::sparse
