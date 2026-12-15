#pragma once
#include "strix/spec/verify/greedy_prefix.hpp"
#include <stdexcept>

namespace strix::minimax::serve {
template<class Row>
std::size_t verified_rows(std::span<const Row> rows, std::span<const std::uint32_t> greedy) {
    // Copy verification admits up to 32 rows, independently of the drafter block.
    if (rows.empty() || rows.size() > 32U || greedy.size() < rows.size() - 1U)
        throw std::invalid_argument("invalid MiniMax verification window");
    return 1U + spec::greedy_matching_prefix(rows.subspan(1), greedy, &Row::token);
}
}
