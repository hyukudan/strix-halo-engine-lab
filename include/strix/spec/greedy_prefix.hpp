#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::spec {

// Candidate i is compared with the target selection preceding its input row.
// The first nonmatching selection remains pending, as does the bonus
// selection after a fully matching window.
inline std::size_t greedy_matching_prefix(std::span<const std::uint32_t> candidates,
                                         std::span<const std::uint32_t> target) {
    const auto mismatch = std::mismatch(candidates.begin(), candidates.end(), target.begin(), target.end());
    return static_cast<std::size_t>(mismatch.first - candidates.begin());
}

// Rows to keep, including the pending input and the row whose selection ends the prefix. The
// caller bounds the physical rows by its output budget. A stop selection is emitted but is
// never consumed as another input. The final selected row is reserved for the correction or bonus.
inline std::size_t greedy_verified_rows(std::span<const std::uint32_t> candidates,
                                       std::span<const std::uint32_t> target, std::size_t limit,
                                       std::span<const std::uint32_t> stops = {}) {
    limit = std::min(limit, target.size());
    if (limit == 0U) return 0U;
    const auto matched = greedy_matching_prefix(candidates, target.first(limit - 1U));
    for (std::size_t row = 0; !stops.empty() && row < matched; ++row)
        if (std::find(stops.begin(), stops.end(), target[row]) != stops.end()) return row + 1U;
    return matched + 1U;
}

// Read selections lazily. The backend may validate each row as it is read; no
// row after a mismatch or a stop belongs to the committed frontier.
template<class Select, class Stop>
std::size_t greedy_verified_tokens(std::span<const std::uint32_t> candidates, Select select, Stop stop,
                                   std::vector<std::uint32_t>& emitted) {
    emitted.clear();
    for (std::size_t row = 0; row < candidates.size(); ++row) {
        const auto token = select(row);
        emitted.push_back(token);
        if (token != candidates[row]) return row;
        if (stop(token)) return row + 1;
    }
    emitted.push_back(select(candidates.size()));
    return candidates.size();
}

// A matching stop is emitted as the pending selection; its input row is not kept.
inline std::size_t greedy_matching_prefix(std::span<const std::uint32_t> candidates,
                                         std::span<const std::uint32_t> target,
                                         std::span<const std::uint32_t> stops) {
    const auto matching = target.first(greedy_matching_prefix(candidates, target));
    const auto stop = std::find_first_of(matching.begin(), matching.end(), stops.begin(), stops.end());
    return static_cast<std::size_t>(stop - matching.begin());
}

template <class Row, class Projection>
inline std::size_t greedy_matching_prefix(std::span<const Row> candidates, std::span<const std::uint32_t> target,
                                          Projection token) {
    const auto mismatch = std::ranges::mismatch(candidates, target, {}, token);
    return static_cast<std::size_t>(mismatch.in1 - candidates.begin());
}

}  // namespace strix::spec
