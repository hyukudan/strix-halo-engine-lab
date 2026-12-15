#include "strix/weight/rot_lut_pack_hip.hpp"

#include "strix/core/rot_lut225.hpp"
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut325.hpp"

#include <stdexcept>
#include <string>

namespace strix::weight::rot_lut::hip_pack {

#ifdef STRIX_ROT_LUT_PACK_HIP_ENABLED
// src/core/rot_lut_pair_coder.hip, instantiated once per H64 pair format. Returns 0 on success, 1 for a non-finite
// rotation, 2 for a scale outside the finite binary16 range (both for the first failing group in [row, group]
// order), -1 for a device failure (detail holds the HIP error).
template <class F>
int code_pairs(std::span<const float> w, unsigned rows, unsigned columns, const PairCoderOptions& options,
               PairCoderResult& out, std::string& detail);
extern template int code_pairs<core::rot_lut325::PairCodebook>(std::span<const float>, unsigned, unsigned,
                                                               const PairCoderOptions&, PairCoderResult&, std::string&);
extern template int code_pairs<core::rot_lut275::PairCodebook>(std::span<const float>, unsigned, unsigned,
                                                               const PairCoderOptions&, PairCoderResult&, std::string&);
extern template int code_pairs<core::rot_lut225::PairCodebook>(std::span<const float>, unsigned, unsigned,
                                                               const PairCoderOptions&, PairCoderResult&, std::string&);
#endif

bool compiled() noexcept {
#ifdef STRIX_ROT_LUT_PACK_HIP_ENABLED
    return true;
#else
    return false;
#endif
}

void code_pair_matrix(std::span<const float> w, std::size_t rows, std::size_t columns,
                      const PairCoderOptions& options, PairCoderResult& out, unsigned bits) {
    const std::string name = device_pack::pair_format_name(bits);
    const auto shape = device_pack::pair_matrix_shape(w, rows, columns, bits, "HIP coder");
#ifdef STRIX_ROT_LUT_PACK_HIP_ENABLED
    std::string detail;
    const int status = bits == 225U
        ? code_pairs<core::rot_lut225::PairCodebook>(w, shape.rows, shape.columns, options, out, detail)
        : bits == 275U
        ? code_pairs<core::rot_lut275::PairCodebook>(w, shape.rows, shape.columns, options, out, detail)
        : code_pairs<core::rot_lut325::PairCodebook>(w, shape.rows, shape.columns, options, out, detail);
    switch (status) {
    case 0: return;
    case 1: throw std::invalid_argument(name + ": nonfinite input or rotation");
    case 2: throw std::overflow_error(name + ": scale outside finite range");
    default: throw std::runtime_error(name + " HIP coder: " + detail);
    }
#else
    (void)shape;
    (void)options;
    (void)out;
    throw std::runtime_error(name + " HIP coder: not built (reconfigure with -DSTRIX_ENABLE_HIP_RUNTIME=ON)");
#endif
}

}  // namespace strix::weight::rot_lut::hip_pack
