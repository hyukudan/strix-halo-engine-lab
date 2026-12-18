#pragma once

// Optional HIP accelerator of the plain coders of the H64 pair formats, rot-lut325-h64-pair-v1 and
// rot-lut275-h64-pair-v1 (strix/core/rot_lut325.hpp, strix/core/rot_lut275.hpp, pack()), for any
// AMD GPU the HIP runtime build targets (Strix Halo gfx1151 included). The device kernel (src/core/rot_lut_pair_coder.hip)
// instantiates the host search itself (strix/core/rot_lut_pair_fit.hpp) over the format's codebook, compiled without
// contraction: its payload equals the CPU payload byte for byte, and it returns the per-group error sums so the
// relative weight error needs no host decode (build::pair_coded_matrix_of_sums gives the CPU coder's bits).
// tests/hip_rot_lut_pack_coder_tests.cpp checks both. Builds without STRIX_ENABLE_HIP_RUNTIME keep compiled() false
// and code_pair_matrix() throws std::runtime_error.
#include "strix/weight/rot_lut_pack_device.hpp"

#include <cstddef>
#include <span>

namespace strix::weight::rot_lut::hip_pack {

using device_pack::PairCoderOptions;
using device_pack::PairCoderResult;

[[nodiscard]] bool compiled() noexcept;

// Plain coder on a HIP device for one [rows, columns] matrix; `bits` is the width word of the format, 325 or 275
// (strix/weight/rot_lut_pack.hpp). Errors are the CPU coder's, for the same
// first failing group in [row, group] order: std::invalid_argument for a bad shape or a non-finite weight or
// rotation, std::overflow_error for a group whose scale leaves the finite binary16 range. Device failures throw
// std::runtime_error. Every device resource is released on every path.
void code_pair_matrix(std::span<const float> w, std::size_t rows, std::size_t columns,
                      const PairCoderOptions& options, PairCoderResult& out, unsigned bits = 325U);

}  // namespace strix::weight::rot_lut::hip_pack
