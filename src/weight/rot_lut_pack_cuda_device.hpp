#pragma once
// The boundary between the host wrapper of the CUDA pair coders (src/weight/rot_lut_pack_cuda.cpp) and their device
// side (src/cuda/core/rot_lut_pair_coder.cu, bodies in src/cuda/core/rot_lut_pair_coder.cuh). Plain types only, so the
// CUDA translation unit never sees the host calibration headers. Every entry returns kOk, kNonFinite (a non-finite
// weight or rotation), kOverflow (a group scale outside the finite binary16 range) or kDeviceError (detail holds the
// CUDA error).
// Home: shared (host packing, CUDA accelerator boundary).
#include <cstddef>
#include <cstdint>
#include <string>

namespace strix::weight::rot_lut::cuda_pack::device {

inline constexpr int kOk = 0, kNonFinite = 1, kOverflow = 2, kDeviceError = -1;

// The H64 pair formats with a device coder (strix/core/rot_lut_pair.hpp).
enum class PairFormat : unsigned { rot_lut325 = 0, rot_lut275 = 1, rot_lut225 = 2 };  // cuda_pack::PairDeviceFormat's values

// Plain coder: the format's pack image of w (rows x columns, source basis), streamed in slabs of whole tile rows.
// row_error / row_energy (rows entries): per row, the sum over its groups in order of the sum over the group's 64
// columns in order of (decoded - w)^2 and w^2, in FP64, decoded in the source basis as View::unpack decodes.
struct PlainRequest {
    const float* w = nullptr;
    std::uint32_t rows = 0, columns = 0;
    int device = 0;
    std::size_t max_chunk_bytes = 0;
};
struct PlainResult {
    std::uint8_t* payload = nullptr;  // the format's Shape{rows, columns}.bytes()
    double* row_error = nullptr;
    double* row_energy = nullptr;
    std::size_t chunks = 0, peak_device_bytes = 0;
};
int code_plain(PairFormat format, const PlainRequest& request, PlainResult& out, std::string& detail);

// Calibrated coder session on one device: the factor stays resident between matrices that share it.
struct CalibSession;
int calib_open(int device, CalibSession*& session, std::string& detail);
void calib_close(CalibSession* session) noexcept;
// The factor in the pair basis: h and u k x k (calib::Factor), v and m the block metrics (k / 64 blocks of 64 x 64,
// pair_calib::block_metrics), and optional block-64 permutation group_order (k / 64 entries, or null for identity).
// Copied to the device; the pointers are not kept.
int calib_bind_factor(CalibSession* session, std::size_t k, const double* h, const double* u, const double* v, const double* m,
                      const std::uint32_t* group_order, std::string& detail);

struct CalibRequest {
    const float* w = nullptr;  // rows x k, source basis
    std::uint32_t rows = 0;
    bool feedback = true, refit = true;
    unsigned sweeps = 3U;
    std::size_t max_slab_bytes = 0;  // device working set of one slab of rows
};
// Per row: the numbers of pair_calib::RowResult, and the chosen codes in [row, group] order (32 pair codes and the
// scale bits of each group).
struct CalibResult {
    std::uint8_t* codes = nullptr;    // rows * k / 64 * 32
    std::uint16_t* scales = nullptr;  // rows * k / 64
    double* weight_error = nullptr;
    double* weight_energy = nullptr;
    double* output_error = nullptr;
    double* output_energy = nullptr;
    double* plain_output_error = nullptr;
    std::size_t slabs = 0, peak_device_bytes = 0;
};
int calib_code(CalibSession* session, PairFormat format, const CalibRequest& request, CalibResult& out, std::string& detail);

// Fast CUDA calibrated coder session (--cuda-fast): GPU FP64 Reverse-Cholesky factor (cuSOLVER + cuBLAS) +
// GPU FP32 FFMA row coder (cublasSgemm + FP32 warp descent).
struct FastCalibSession;
int fast_calib_open(int device, FastCalibSession*& session, std::string& detail);
void fast_calib_close(FastCalibSession* session) noexcept;
int fast_calib_build_factor(FastCalibSession* session, std::size_t k, const double* raw_moments_lower, double damp, bool act_order,
                            double bound, double& identity_error, std::string& detail);
int fast_calib_bind_factor(FastCalibSession* session, std::size_t k, const double* h, const double* u, const double* v, const double* m,
                           const std::uint32_t* group_order, std::string& detail);
int fast_calib_code(FastCalibSession* session, PairFormat format, const CalibRequest& request, CalibResult& out, std::string& detail);

}  // namespace strix::weight::rot_lut::cuda_pack::device
