#pragma once

// Optional CUDA accelerator of the plain coders of the H64 pair formats: rot-lut325-h64-pair-v1
// (strix/core/rot_lut325.hpp, pack()) and rot-lut275-h64-pair-v1 (strix/core/rot_lut275.hpp, pack()).
// The device coder is a bitwise port of the formats' quantize: the same FP32 H64 rotation, the same FP64 scale
// search without contraction (--fmad=false), the same tie rules. Its payload equals the CPU payload byte for byte;
// tests/cuda_core/rot_lut_pack_coder_tests.cpp checks that. Builds without STRIX_ENABLE_CUDA keep compiled() false
// and code_pair_matrix() throws std::runtime_error.
#include "strix/weight/rot_lut_pack_device.hpp"

#include <cstddef>
#include <span>

namespace strix::weight::rot_lut::cuda_pack {

// The slab budget and result every device pair coder shares (strix/weight/rot_lut_pack_device.hpp). This coder
// leaves has_error_sums false: the caller measures the image with build::pair_coded_matrix.
using device_pack::PairCoderOptions;
using device_pack::PairCoderResult;

[[nodiscard]] bool compiled() noexcept;

// Plain coder on CUDA for one [rows, columns] matrix; `bits` is the width word of the format, 325 or 275 (the pack
// tools' spelling, strix/weight/rot_lut_pack.hpp). Shape and input errors throw what the CPU coder
// throws (std::invalid_argument for a bad shape, a non-finite weight or rotation; std::overflow_error for a group
// whose scale leaves the finite binary16 range); device failures throw std::runtime_error.
void code_pair_matrix(std::span<const float> w, std::size_t rows, std::size_t columns,
                      const PairCoderOptions& options, PairCoderResult& out, unsigned bits = 325U);

}  // namespace strix::weight::rot_lut::cuda_pack
