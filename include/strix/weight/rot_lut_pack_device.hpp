#pragma once

// What the optional device accelerators of the plain H64 pair coder share (strix/weight/rot_lut_pack_cuda.hpp,
// strix/weight/rot_lut_pack_hip.hpp): the slab budget, the result and the host-side shape check. Backend-neutral.
// Home: shared (host packing).
#include "strix/core/rot_lut225.hpp"
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut325.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::weight::rot_lut::device_pack {

struct PairCoderOptions {
    int device = 0;
    // Device bytes of one streamed slab of FP32 source rows (rounded to whole tile rows, at least one tile row).
    // Peak device memory is about 1.1x this value (1.2x with the error sums), independent of the matrix size.
    std::size_t max_chunk_bytes = std::size_t{256} << 20U;
};

struct PairCoderResult {
    std::vector<std::uint8_t> payload;  // the format's image, exactly its pack(shape, w)
    std::size_t chunks = 0;             // streamed slabs
    std::size_t peak_device_bytes = 0;  // device allocation of the slab buffers
    // Set by coders that also return the error of the image (rot_lut_pair::fit::group_error added over the groups of
    // each row, then over the rows, in order): build::pair_coded_matrix_of_sums then needs no host decode.
    bool has_error_sums = false;
    double weight_error = 0.0, weight_energy = 0.0;
};

// The format name of a pair width word (325: rot-lut325, 275: rot-lut275, 225: rot-lut225), or std::invalid_argument.
inline std::string pair_format_name(unsigned bits) {
    if (bits != 325U && bits != 275U && bits != 225U)
        throw std::invalid_argument("rot-lut pair device coder: width word must be 325, 275 or 225");
    return bits == 225U ? "rot-lut225" : bits == 275U ? "rot-lut275" : "rot-lut325";
}

// The checked [rows, columns] of a pair matrix of width `bits`, or std::invalid_argument as the CPU coder throws for
// it. Both pair formats share the tile geometry, so one check serves both.
struct PairMatrixSize {
    std::uint32_t rows = 0, columns = 0;
    std::size_t bytes = 0;  // the image: the format's Shape{rows, columns, 1}.bytes()
};
inline PairMatrixSize pair_matrix_shape(std::span<const float> w, std::size_t rows, std::size_t columns, unsigned bits,
                                        std::string_view coder) {
    const std::string name = pair_format_name(bits) + " " + std::string(coder);
    if (rows == 0U || rows > UINT32_MAX || columns > UINT32_MAX || w.size() != rows * columns)
        throw std::invalid_argument(name + ": bad matrix size");
    const auto r = static_cast<std::uint32_t>(rows), k = static_cast<std::uint32_t>(columns);
    const std::size_t bytes = bits == 225U ? core::rot_lut225::Shape{r, k, 1U}.bytes()
                            : bits == 275U ? core::rot_lut275::Shape{r, k, 1U}.bytes()
                                           : core::rot_lut325::Shape{r, k, 1U}.bytes();
    if (bytes == 0U) throw std::invalid_argument(name + ": a matrix needs complete 64-column groups and tiles");
    return {r, k, bytes};
}

}  // namespace strix::weight::rot_lut::device_pack
