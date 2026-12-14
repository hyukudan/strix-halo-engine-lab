#include "strix/weight/rot_lut_pack_cuda.hpp"

#include "strix/core/rot_lut325.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strix::weight::rot_lut::cuda_pack {

#ifdef STRIX_ROT_LUT_PACK_CUDA_ENABLED
// src/cuda/core/rot_lut325_coder.cu. Returns 0 on success, 1 for a non-finite rotation, 2 for a scale outside
// the finite binary16 range, -1 for a device failure (detail holds the CUDA error).
int code_pair_matrix_cuda(std::span<const float> w, std::uint32_t rows, std::uint32_t columns,
                          const PairCoderOptions& options, PairCoderResult& out, std::string& detail);
#endif

bool compiled() noexcept {
#ifdef STRIX_ROT_LUT_PACK_CUDA_ENABLED
    return true;
#else
    return false;
#endif
}

void code_pair_matrix(std::span<const float> w, std::size_t rows, std::size_t columns,
                      const PairCoderOptions& options, PairCoderResult& out) {
    if (rows == 0U || rows > UINT32_MAX || columns > UINT32_MAX || w.size() != rows * columns)
        throw std::invalid_argument("rot-lut325 CUDA coder: bad matrix size");
    const core::rot_lut325::Shape shape{static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(columns), 1U};
    if (shape.bytes() == 0U)
        throw std::invalid_argument("rot-lut325 CUDA coder: a matrix needs complete 64-column groups and tiles");
    for (const float v : w)
        if (!std::isfinite(v)) throw std::invalid_argument("rot-lut325: nonfinite input or rotation");
#ifdef STRIX_ROT_LUT_PACK_CUDA_ENABLED
    std::string detail;
    switch (code_pair_matrix_cuda(w, shape.rows, shape.columns, options, out, detail)) {
    case 0: return;
    case 1: throw std::invalid_argument("rot-lut325: nonfinite input or rotation");
    case 2: throw std::overflow_error("rot-lut325: scale outside finite range");
    default: throw std::runtime_error("rot-lut325 CUDA coder: " + detail);
    }
#else
    (void)options;
    (void)out;
    throw std::runtime_error("rot-lut325 CUDA coder: not built (reconfigure with -DSTRIX_ENABLE_CUDA=ON)");
#endif
}

}  // namespace strix::weight::rot_lut::cuda_pack
