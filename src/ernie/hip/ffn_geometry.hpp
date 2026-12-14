#pragma once
// ERNIE FFN shapes and the live row bound used by both scratch and dispatch.
#include "moe_core/expert_rows_plan.hpp"
#include "strix/model_data/ernie_5_5_flash_preview.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::ernie::device {

namespace ffn_spec = model_data::ernie_5_5_flash_preview;
inline constexpr unsigned kFfnTopK = ffn_spec::moe::num_experts_per_tok;
inline constexpr unsigned kFfnExperts = ffn_spec::moe::n_routed_experts;
inline constexpr unsigned kFfnLatent = ffn_spec::moe::moe_latent_size;
inline constexpr unsigned kFfnHidden = ffn_spec::dims::hidden;
inline constexpr unsigned kFfnExpertWidth = ffn_spec::moe::moe_intermediate_size;
inline constexpr unsigned kFfnTileMin = 4U;
inline constexpr unsigned kFfnSweepRows = 128U;

[[nodiscard]] constexpr unsigned ffn_chunk_rows(unsigned capacity, bool tp, bool grouped, bool iu4 = false) {
    return moe_core::expert_rows::chunk_rows(capacity, kFfnSweepRows, tp, grouped, iu4);
}

// One rank shares this storage across layers. The CSR plan, optional
// grouped images and requantization workspace are separate allocations.
[[nodiscard]] constexpr std::size_t ffn_moe_bytes(std::size_t rows) {
    constexpr auto floats = 3U * kFfnLatent + 2U * kFfnExperts + 3U * kFfnTopK * kFfnExpertWidth +
                            kFfnTopK * kFfnLatent + 2U * kFfnHidden + 3U * kFfnExpertWidth + kFfnTopK;
    return rows * (floats * sizeof(float) + kFfnTopK * sizeof(std::uint32_t));
}

}  // namespace strix::ernie::device
