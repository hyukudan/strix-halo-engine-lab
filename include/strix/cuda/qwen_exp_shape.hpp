#pragma once
// Compiled shape of the CUDA Qwen exp engine (src/cuda/models/qwen). The geometry rows are the backend-neutral
// strix/qwen/model_geometry.hpp table (models/*.toml -> strix-model-gen), shared with the HIP resolver. The engine is
// the same source for every described Qwen exp model; its translation units are compiled once per shape, selected
// by STRIX_QWEN_EXP_SHAPE (cmake/QwenCuda.cmake strix_qwen_cuda_shape): 0 = Qwen3.8 Flash Next (the default
// build: every constant keeps its value, so its machine code is unchanged), 1 = Qwen4-35B-A3B. One build holds one
// shape; its binaries carry the shape suffix (shape_suffix) and refuse a GGUF of another shape at load
// (qwen_prefill_driver.cu read_model_geometry). Host-only (no CUDA include).
#include <cstdint>
#include <string_view>

#include "strix/qwen/model_geometry.hpp"

#ifndef STRIX_QWEN_EXP_SHAPE
#define STRIX_QWEN_EXP_SHAPE 0
#endif

namespace strix::cuda::qwen_exp {

using ModelGeometry = ::strix::qwen::ModelGeometry;
using Shape = ModelGeometry;
inline constexpr const Shape& kFlashNext = ::strix::qwen::kFlashNext;
inline constexpr const Shape& kQwen4_35b = ::strix::qwen::kQwen4_35b;
inline constexpr const auto& kShapes = ::strix::qwen::kGeometries;

#if STRIX_QWEN_EXP_SHAPE == 0
inline constexpr const Shape& kShape = kFlashNext;
inline constexpr auto& kDrafterArms = ::strix::model_data::qwen3_8_flash_next::drafter::arms;
#elif STRIX_QWEN_EXP_SHAPE == 1
inline constexpr const Shape& kShape = kQwen4_35b;
inline constexpr auto& kDrafterArms = ::strix::model_data::qwen4_35b_a3b::drafter::arms;
#else
#error "STRIX_QWEN_EXP_SHAPE: 0 (Flash Next) or 1 (Qwen4-35B-A3B)"
#endif

// The shape a GGUF describes (general.architecture + <arch>.embedding_length + <arch>.block_count), or nullptr: the
// shared selector with both keys required.
[[nodiscard]] constexpr const Shape* shape_for(std::string_view architecture, std::uint64_t hidden,
                                               std::uint64_t blocks) {
    return ::strix::qwen::select_geometry(architecture, hidden, blocks);
}

}  // namespace strix::cuda::qwen_exp
