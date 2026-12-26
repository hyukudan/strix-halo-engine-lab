#pragma once

#include "strix/spec/draft/draft_rows.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strix::spec {

// Read immediately after the forward, while the output and compact group map are live.
// The physical pitch may include padding which must never enter the candidate set.
template<class Copy>
void read_mtp_row(const float* base, std::uint32_t rows, std::uint32_t row, std::uint32_t pitch,
                  const DraftRows* subset, std::vector<float>& logits, std::vector<std::uint32_t>& ids, Copy copy) {
    const auto width = subset ? subset->rows() : pitch;
    if (!base || row >= rows || !width || width > pitch) throw std::invalid_argument("invalid MTP logits row");
    ids.clear();
    if (subset) {
        ids.resize(width);
        for (std::uint32_t i = 0; i < width; ++i) ids[i] = subset->token(i);
    }
    logits.resize(width);
    copy(base + std::size_t{row} * pitch, logits.data(), width);
}

}  // namespace strix::spec
