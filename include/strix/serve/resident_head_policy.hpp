#pragma once

#include "strix/core/rows.hpp"
#include "strix/logit_rows.hpp"

#include <string_view>

namespace strix::serve {

inline constexpr unsigned kResidentWideHeadRows = 64U;
inline constexpr std::string_view kResidentWideBf16HeadIdentity = "resident-cuda-bf16-head-mma3-padded@1";
inline constexpr std::string_view kResidentInt8HeadIdentity = "resident-int8-head-cuda-wide-w8a8@2";

[[nodiscard]] constexpr bool resident_screened_pick(bool built, bool pick_next, bool multi_pick,
                                                    bool needs_scores) noexcept {
    return built && pick_next && !multi_pick && !needs_scores;
}

[[nodiscard]] constexpr bool resident_screened_rows(bool available, bool needs_scores,
                                                    unsigned rows, unsigned capacity) noexcept {
    return available && !needs_scores && rows != 0U && rows <= capacity;
}

// A checkpoint can already contain the rows required by the last CUDA MMA tile.
// The larger pitch is internal to the CUDA decoder. Consumers still see live outputs.
[[nodiscard]] constexpr unsigned resident_cuda_mma_head_outputs(unsigned inputs, unsigned live,
                                                                unsigned stored) noexcept {
    if (inputs == 0U || inputs % core::rows::kBlockIn != 0U || live == 0U || live > stored) return 0U;
    const auto tail = live % core::rows::kTileOut;
    const auto pad = tail == 0U ? 0U : core::rows::kTileOut - tail;
    return pad <= stored - live ? live + pad : 0U;
}

[[nodiscard]] constexpr std::size_t resident_logit_pitch(bool hip, unsigned inputs, unsigned live,
                                                          unsigned stored) noexcept {
    const auto tiled = hip ? 0U : resident_cuda_mma_head_outputs(inputs, live, stored);
    return tiled != 0U ? tiled : head::logit_row_pitch(live);
}

}  // namespace strix::serve
