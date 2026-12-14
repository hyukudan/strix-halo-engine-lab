#pragma once

// Optional CUDA accelerator of the plain coders of the H64 pair formats: rot-lut325-h64-pair-v1
// (strix/core/rot_lut325.hpp, pack()) and rot-lut275-h64-pair-v1 (strix/core/rot_lut275.hpp, pack()).
// The device coder is a bitwise port of the formats' quantize: the same FP32 H64 rotation, the same FP64 scale
// search without contraction (--fmad=false), the same tie rules. Its payload equals the CPU payload byte for byte;
// tests/cuda_core/rot_lut_pack_coder_tests.cpp checks that. Builds without STRIX_ENABLE_CUDA keep compiled() false
// and code_pair_matrix() throws std::runtime_error.
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::weight::rot_lut::cuda_pack {

struct PairCoderOptions {
    int device = 0;
    // Device bytes of one streamed slab of FP32 source rows (rounded to whole tile rows, at least one tile row).
    // Peak device memory is about 1.1x this value, independent of the matrix size.
    std::size_t max_chunk_bytes = std::size_t{256} << 20U;
};

struct PairCoderResult {
    std::vector<std::uint8_t> payload;  // the image, exactly the format's pack(shape, w)
    std::size_t chunks = 0;             // streamed slabs
    std::size_t peak_device_bytes = 0;  // device allocation of the slab buffers
};

[[nodiscard]] bool compiled() noexcept;

// Plain coder on CUDA for one [rows, columns] matrix; `bits` is the width word of the format, 325 or 275 (the pack
// tools' spelling, strix/weight/rot_lut_pack.hpp). Shape and input errors throw what the CPU coder
// throws (std::invalid_argument for a bad shape, a non-finite weight or rotation; std::overflow_error for a group
// whose scale leaves the finite binary16 range); device failures throw std::runtime_error.
void code_pair_matrix(std::span<const float> w, std::size_t rows, std::size_t columns,
                      const PairCoderOptions& options, PairCoderResult& out, unsigned bits = 325U);

}  // namespace strix::weight::rot_lut::cuda_pack
