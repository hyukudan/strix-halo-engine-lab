#pragma once

// Optional CUDA accelerators of the H64 pair coders (strix/core/rot_lut_pair.hpp): rot-lut325-h64-pair-v1
// (strix/core/rot_lut325.hpp) and rot-lut275-h64-pair-v1 (strix/core/rot_lut275.hpp).
//
// Plain coder: a bitwise port of the formats' quantize and pack (the same FP32 H64 rotation, the same FP64 scale search
// without contraction, the same tie rules); its payload equals the CPU payload byte for byte. It also returns the FP64
// error sums of the decoded weights (has_error_sums), so the host does not decode the image again
// (build::pair_coded_matrix_of_sums). A failure is the CPU coder's for the same first failing group in [row, group]
// order.
//
// Calibrated coder (PairCalibDevice): pair_calib::code_rows of strix/weight/host_rot_lut_pair_calib.hpp on the device,
// with the same codes and the same per-row numbers: every sum that reaches a decision keeps the host's order and
// rounding (src/cuda/core/rot_lut_pair_coder.cuh). The factor stays resident between matrices that share it.
// build::code_pair_matrix<P>(PairCalibDevice&, ...) in strix/weight/rot_lut_pack_build.hpp is the entry.
//
// tests/cuda_core/rot_lut_pack_coder_tests.cpp checks both against the CPU coders. Builds without STRIX_ENABLE_CUDA
// keep compiled() false; code_pair_matrix() and PairCalibDevice throw std::runtime_error.
// Home: shared (host packing, CUDA accelerator).
#include "strix/weight/rot_lut_pack_device.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace strix::weight::rot_lut::calib {
struct Factor;
}

namespace strix::weight::rot_lut::cuda_pack {

// The slab budget and result every device pair coder shares (strix/weight/rot_lut_pack_device.hpp). This coder sets
// has_error_sums with the image's error and energy sums.
using device_pack::PairCoderOptions;
using device_pack::PairCoderResult;

[[nodiscard]] bool compiled() noexcept;

// Plain coder on CUDA for one [rows, columns] matrix; `bits` is the width word of the format, 325 or 275 (the pack
// tools' spelling, strix/weight/rot_lut_pack.hpp). Errors are the CPU coder's, for the same first failing group in
// [row, group] order: std::invalid_argument for a bad shape or a non-finite weight or rotation, std::overflow_error
// for a group whose scale leaves the finite binary16 range. Device failures throw std::runtime_error.
void code_pair_matrix(std::span<const float> w, std::size_t rows, std::size_t columns,
                      const PairCoderOptions& options, PairCoderResult& out, unsigned bits = 325U);

// The pair formats with a device coder.
enum class PairDeviceFormat : unsigned { rot_lut325 = 0, rot_lut275 = 1, rot_lut225 = 2 };

struct PairCalibOptions {
    int device = 0;
    // Device working set of one slab of rows besides the resident factor (2 k^2 + 2 k * 64 doubles). A row costs
    // about 36 k bytes, so the default holds 2304 x 5120 in one slab; rows are independent, slabs change no byte.
    std::size_t max_slab_bytes = std::size_t{2} << 30U;
    // Fast mode (--cuda-fast): GPU FP64 Reverse-Cholesky factor + FP32 FFMA row coder (not bitwise identical to CPU
    // FP64, ~50x-100x faster on workstation Blackwell). Default false keeps bit-exact FP64 parity with CPU.
    bool fast = false;
};

// The calibrated codes of one matrix and pair_calib::MatrixResult (the per-row sums added in row order).
struct PairCalibRows {
    std::vector<std::uint8_t> codes;    // rows * k / 64 groups of 32 pair codes, [row, group] order
    std::vector<std::uint16_t> scales;  // rows * k / 64 scale bits
    double weight_error = 0.0, weight_energy = 0.0, output_error = 0.0, output_energy = 0.0, plain_output_error = 0.0;
    std::size_t slabs = 0, peak_device_bytes = 0;
    bool factor_uploaded = false;  // this call copied its factor to the device
};

// One device session of the calibrated coder. Not thread safe; one matrix at a time.
class PairCalibDevice {
public:
    explicit PairCalibDevice(const PairCalibOptions& options = {});
    ~PairCalibDevice();
    PairCalibDevice(const PairCalibDevice&) = delete;
    PairCalibDevice& operator=(const PairCalibDevice&) = delete;

    // w: rows x factor->k in the source basis (rotated on the device). The codes and sums of
    // pair_calib::code_rows<P>(rotated rows, factor, {feedback, refit, sweeps}). The factor is kept (and stays on the
    // device) until another one is passed; its block metrics are computed on `threads` host threads, which never
    // changes them. Throws what the host coder throws: std::invalid_argument for a non-finite weight or rotation,
    // std::overflow_error for a plain group scale outside the finite binary16 range; std::runtime_error for a device
    // failure.
    void code_rows(PairDeviceFormat format, std::span<const float> w, std::size_t rows, const std::shared_ptr<const calib::Factor>& factor,
                   bool feedback, bool refit, unsigned sweeps, PairCalibRows& out, unsigned threads = 1U);

    // Fast-mode GPU factor builder (--cuda-fast): builds the FP64 Reverse-Cholesky factor directly on the GPU from
    // source-basis moments (lower triangle filled, k x k), caches it by `factor_token` (0 = never reuse), and returns
    // the 32-probe Rademacher identity_error. Requires PairCalibOptions::fast == true.
    double bind_moments_gpu(std::uint64_t factor_token, std::span<const double> raw_moments_lower, std::size_t k, double damp,
                            bool act_order, bool& rebuilt, double bound = 1.0e-5);

    // Codes rows against the factor currently resident on the device (built by bind_moments_gpu). Requires fast == true.
    void code_rows_resident(PairDeviceFormat format, std::span<const float> w, std::size_t rows, std::size_t columns, bool feedback,
                            bool refit, unsigned sweeps, PairCalibRows& out);

    [[nodiscard]] bool fast() const noexcept;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace strix::weight::rot_lut::cuda_pack
