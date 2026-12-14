#include "strix/weight/rot_lut_pack_cuda.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strix::weight::rot_lut::cuda_pack {

#ifdef STRIX_ROT_LUT_PACK_CUDA_ENABLED
// src/cuda/core/rot_lut_pair_coder.cu. Returns 0 on success, 1 for a non-finite rotation, 2 for a scale outside
// the finite binary16 range, -1 for a device failure (detail holds the CUDA error).
int code_pair_matrix_cuda(unsigned bits, std::span<const float> w, std::uint32_t rows, std::uint32_t columns,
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
                      const PairCoderOptions& options, PairCoderResult& out, unsigned bits) {
    const std::string name = device_pack::pair_format_name(bits);
    const auto shape = device_pack::pair_matrix_shape(w, rows, columns, bits, "CUDA coder");
    for (const float v : w)
        if (!std::isfinite(v)) throw std::invalid_argument(name + ": nonfinite input or rotation");
#ifdef STRIX_ROT_LUT_PACK_CUDA_ENABLED
    std::string detail;
    switch (code_pair_matrix_cuda(bits, w, shape.rows, shape.columns, options, out, detail)) {
    case 0: return;
    case 1: throw std::invalid_argument(name + ": nonfinite input or rotation");
    case 2: throw std::overflow_error(name + ": scale outside finite range");
    default: throw std::runtime_error(name + " CUDA coder: " + detail);
    }
#else
    (void)shape;
    (void)options;
    (void)out;
    throw std::runtime_error(name + " CUDA coder: not built (reconfigure with -DSTRIX_ENABLE_CUDA=ON)");
#endif
}

}  // namespace strix::weight::rot_lut::cuda_pack
