#pragma once

#include "cpu/core/isa.hpp"
#include "strix/weight/rot_lut_pack.hpp"

namespace strix::cpu {

// Pack-exact integer projection of an already admitted matrix (M = 1..64).
// This is not permission to replace a checkpoint matrix with a low-bit pack.
// Retain the activation image across compatible matrices of the same width.
void prepare_rot_lut(std::span<const float> input, std::size_t width, weight::rot_lut::ActivationPack& pack);
using RotLutKernel = void(const weight::rot_lut::PackMatrix&, const weight::rot_lut::ActivationPack&, std::span<float>);
[[nodiscard]] RotLutKernel* rot_lut_kernel(const Caps& mask) noexcept;

}  // namespace strix::cpu
