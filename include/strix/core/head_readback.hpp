#pragma once

#include "strix/head_argmax.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::core {

// A disjoint run of complete score rows needed by a host policy. The other
// rows need only their raw greedy ids. The owner retains each span until wait.
struct ScoreReadback {
    std::size_t first;
    std::span<float> output;
};

// Strict left-to-right maximum, including its behavior on a nonfinite row.
// A compact finite pick ties on the lowest id. A nonfinite pick must instead
// replay this rule on the original logits, including a possible NaN in row[0].
[[nodiscard]] inline std::uint32_t first_argmax(std::span<const float> row) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < row.size(); ++i)
        if (row[i] > row[best]) best = i;
    return static_cast<std::uint32_t>(best);
}

// A reader enqueues the resident greedy reduction and the requested copies
// on one stream. Supplying host_logits selects the original full copy and
// host argmax. Validate the layout before enqueuing any transfer.
template <class Reader>
void read_head_rows(Reader& reader, unsigned width, std::span<std::uint32_t> ids,
                    std::span<const ScoreReadback> copies = {}, std::vector<float>* host_logits = nullptr) {
    if (!width || ids.empty() || ids.size() > std::numeric_limits<std::size_t>::max() / sizeof(float) / width)
        throw std::invalid_argument("invalid head readback shape");
    std::size_t next = 0, retained = 0;
    for (const auto& [first, output] : copies) {
        const auto count = output.size() / width;
        if (!count || output.size() % width || first < next || first > ids.size() || count > ids.size() - first)
            throw std::invalid_argument("invalid score readback");
        next = first + count;
        retained += count;
    }
    if (host_logits) {
        host_logits->resize(ids.size() * width);
        reader.copy(0U, *host_logits);
        reader.wait();
        const auto all = std::span<const float>(*host_logits);
        for (std::size_t i = 0; i < ids.size(); ++i)
            ids[i] = first_argmax(all.subspan(i * width, width));
        for (const auto& [first, output] : copies)
            std::ranges::copy(all.subspan(first * width, output.size()), output.begin());
        return;
    }
    const bool compact = retained != ids.size();
    if (compact) reader.reduce();
    for (const auto& [first, output] : copies) reader.copy(first, output);
    reader.wait();

    if (compact)
        for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = reader.token(i);
    for (const auto& [first, output] : copies)
        for (std::size_t i = 0; i < output.size() / width; ++i)
            ids[first + i] = first_argmax(output.subspan(i * width, width));

    // Only rejected, unretained rows require a second transfer.
    std::vector<float> fallback;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == head_argmax::kNone) {
            fallback.resize(width);
            reader.copy(i, fallback);
            reader.wait();
            ids[i] = first_argmax(fallback);
        } else if (ids[i] >= width) {
            throw std::runtime_error("invalid resident greedy id");
        }
    }
}

}  // namespace strix::core
