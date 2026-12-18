#pragma once

#include "strix/env_flags.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/pair/tensor_collectives.hpp"
#include "strix/profile/pair_collectives.hpp"

namespace strix::glm {

// Explicit FAST/TURBO opt-in (glm-pf-wire-bf16-v1): the per-layer sequence-parallel AG and RS travel as BF16 images.
// Final hidden gathers (LM head, MTP prompt cache, drafter seed) keep FP32 in every setting.
inline bool prefill_wire_bf16() {
    return envcfg::choice("STRIX_GLM_PF_WIRE_BF16", {"0", "1"}, 0) == 1;
}

inline constexpr pair::TensorCollectives kTensorCollectives{
    static_cast<unsigned>(model_data::glm_5_3_flash::dims::hidden), pair::NormImage::fp32, true, true};

inline constexpr profile::DefaultItem kOwnerNorm{
    "pf-seqpar", "STRIX_GLM_PF_SEQPAR", "auto", "0",
    "Guard: ordinary TP2 ownership, pipeline-capable prefill and at least two rows; auto declines to legacy",
    false, true};

}  // namespace strix::glm
