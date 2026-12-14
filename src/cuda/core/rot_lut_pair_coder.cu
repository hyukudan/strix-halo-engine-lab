// Plain coder of the H64 pair formats (rot-lut325-h64-pair-v1, rot-lut275-h64-pair-v1) on CUDA: one thread codes one
// 64-weight group. A bitwise port of the shared plain search and pack (src/core/rot_lut_pair_body.hpp, with the
// format traits of src/core/rot_lut325.cpp and src/core/rot_lut275.cpp): FP32 signs + ascending-stride H64 with 1/8
// scale, FP64 scale search compiled with --fmad=false (no contraction, IEEE division and sqrt), the same seeds, the
// same four refinement steps and the same tie rules. The source streams through the device in slabs of whole tile
// rows, so device memory is bounded by PairCoderOptions::max_chunk_bytes, not by the matrix.
#include "strix/weight/rot_lut_pack_cuda.hpp"

#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut325.hpp"
#include "strix/weight/formats/ieee_half.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strix::weight::rot_lut::cuda_pack {
namespace {

namespace rl = strix::core::rot_lut_pair;
namespace r325 = strix::core::rot_lut325;
namespace r275 = strix::core::rot_lut275;
namespace half = strix::weight::ieee_half;

// r325::kX / r325::kY (std::array is not device-visible without relaxed constexpr).
__constant__ int kX[16]{11, 53, -11, -53, 29, 87, -29, -87, 12, 40, -12, -40, 72, 119, -72, -119};
__constant__ int kY[16]{34, 35, 12, 13, 89, 124, 60, 64, -34, -35, -12, -13, -89, -124, -60, -64};
// The eight magnitude points of rot-lut275, read from its tables at compile time.
__constant__ int kX275[8]{r275::kX[0], r275::kX[1], r275::kX[2], r275::kX[3], r275::kX[4], r275::kX[5], r275::kX[6], r275::kX[7]};
__constant__ int kY275[8]{r275::kY[0], r275::kY[1], r275::kY[2], r275::kY[3], r275::kY[4], r275::kY[5], r275::kY[6], r275::kY[7]};

constexpr int kOk = 0, kNonFinite = 1, kOverflow = 2;

struct PackedGroup {
    unsigned words[6]{};
    std::uint16_t scale{};
};

// A format as the coder reads it: geometry, start scales, the magnitude search and the place of a pair code in the
// group's words. The magnitude levels of a search result are level_x / level_y of the code before its signs.
struct Coder325 {
    using Shape = r325::Shape;
    static constexpr unsigned kTileBytes = r325::kTileBytes, kMagic = r325::kMagic, kScaleOffset = r325::kScaleOffset, kWords = 6;
    static constexpr double kSeedRms = 64.0 / 51.0, kSeedPeak = 64.0 / 124.0, kSeedFlat = 64.0 / 12.0, kSeedTail = 64.0 / 41.0;
    __device__ static constexpr unsigned word_offset(unsigned lane, unsigned word) {
        return word < 4U ? 16U * lane + 4U * word : 16U * rl::kLanes + 8U * lane + 4U * (word - 4U);
    }
    __device__ static unsigned nearest(double a, double b, double scale) {
        unsigned code = 0U;
        double distance = CUDART_INF;
        for (unsigned c = 0U; c < 4U; ++c) {
            const unsigned ix = 4U * c + static_cast<unsigned>(2.0 * a > scale * (kX[4U * c] + kX[4U * c + 1U]));
            const unsigned iy = c + 4U * static_cast<unsigned>(2.0 * b > scale * (kY[c] + kY[c + 4U]));
            const double dx = a - scale * kX[ix], dy = b - scale * kY[iy];
            const double d = dx * dx + dy * dy;
            if (d < distance) {
                distance = d;
                code = ix | (iy << 2U);
            }
        }
        return code;
    }
    __device__ static int level_x(unsigned code) { return kX[code & 15U]; }
    __device__ static int level_y(unsigned code) { return kY[code >> 2U]; }
    __device__ static unsigned with_signs(unsigned code, bool x_negative, bool y_negative) {
        return code | (x_negative ? 2U : 0U) | (y_negative ? 32U : 0U);
    }
    __device__ static void place(unsigned* words, unsigned strip8, unsigned j, unsigned code) {
        const unsigned strip = strip8 % 4U, base = strip8 / 4U * 3U;
        if (strip < 3U) {
            words[base + strip] |= code << (8U * j);
        } else {
            for (unsigned w = 0U; w < 3U; ++w) words[base + w] |= ((code >> (2U * w)) & 3U) << (8U * j + 6U);
        }
    }
};

struct Coder275 {
    using Shape = r275::Shape;
    static constexpr unsigned kTileBytes = r275::kTileBytes, kMagic = r275::kMagic, kScaleOffset = r275::kScaleOffset, kWords = 5;
    static constexpr double kSeedRms = 64.0 / r275::kRmsLevel, kSeedPeak = 64.0 / r275::kTopLevel, kSeedFlat = 64.0 / r275::kFlatLevel,
                            kSeedTail = 64.0 / (0.8 * r275::kRmsLevel);
    // Four nibble words, then the mask word.
    __device__ static constexpr unsigned word_offset(unsigned lane, unsigned word) {
        return word < 4U ? r275::kNibbleBytes * lane + 4U * word : r275::kMaskOffset + r275::kMaskBytes * lane;
    }
    __device__ static unsigned nearest(double a, double b, double scale) {
        unsigned code = 0U;
        double distance = CUDART_INF;
        for (unsigned c = 0U; c < 8U; ++c) {
            const double dx = a - scale * kX275[c], dy = b - scale * kY275[c];
            const double d = dx * dx + dy * dy;
            if (d < distance) {
                distance = d;
                code = c;
            }
        }
        return code;
    }
    __device__ static int level_x(unsigned code) { return kX275[code]; }
    __device__ static int level_y(unsigned code) { return kY275[code]; }
    __device__ static unsigned with_signs(unsigned code, bool x_negative, bool y_negative) {
        return code | (x_negative ? 8U : 0U) | (x_negative != y_negative ? 16U : 0U);
    }
    __device__ static void place(unsigned* words, unsigned strip, unsigned j, unsigned code) {
        words[strip / 2U] |= (code & 15U) << (8U * j + 4U * (strip & 1U));
        words[4] |= ((code >> 4U) & 1U) << (8U * j + strip);
    }
};

template <class F>
__device__ constexpr unsigned lane_tag(unsigned rows, unsigned columns, unsigned lane) {
    const unsigned fields[]{F::kMagic, rows, columns, 1U};
    return (fields[lane / 8U] >> (4U * (lane % 8U))) & 15U;
}

__device__ bool encode_scale(double target, std::uint16_t& bits) {
    std::uint16_t h{};
    if (target > static_cast<double>(half::decode(0x7bf8U)) || !half::encode_finite(static_cast<float>(target), h))
        return false;
    bits = static_cast<std::uint16_t>(h & 0x7ff8U);
    if (bits != 0x7bf8U) {
        const auto next = static_cast<std::uint16_t>(bits + 8U);
        const double mid = 0.5 * (static_cast<double>(half::decode(bits)) + static_cast<double>(half::decode(next)));
        if (target > mid || (target == mid && (bits & 8U))) bits = next;
    }
    return true;
}

// core/hadamard_reference.hpp: ascending stride, then times 1/sqrt(64) = 0.125 (exact).
__device__ void fwht64(float* x) {
#pragma unroll
    for (unsigned stride = 1U; stride < rl::kGroup; stride *= 2U)
#pragma unroll
        for (unsigned base = 0U; base < rl::kGroup; base += 2U * stride)
#pragma unroll
            for (unsigned j = 0U; j < stride; ++j) {
                const float left = x[base + j], right = x[base + j + stride];
                x[base + j] = left + right;
                x[base + j + stride] = left - right;
            }
#pragma unroll
    for (unsigned i = 0U; i < rl::kGroup; ++i) x[i] *= 0.125F;
}

// Body::Fit::refine. `error` starts at +infinity like the CPU, so a group whose every seed overflows keeps an infinite
// error and is reported, never silently coded as zero.
template <class F>
__device__ void refine(const float* x, double target, PackedGroup& best, double& error) {
    std::uint16_t previous = 0xffffU;
    for (unsigned iter = 0U; iter < 4U; ++iter) {
        PackedGroup trial{};
        if (!encode_scale(target, trial.scale) || trial.scale == previous) break;
        previous = trial.scale;
        const double scale = static_cast<double>(half::decode(trial.scale) * rl::kUnit);  // FP32 product, as the CPU
        double dot = 0.0;
        unsigned norm = 0U;
        for (unsigned i = 0U; i < rl::kGroup; i += 8U) {
            for (unsigned j = 0U; j < 4U; ++j) {
                const float u = x[i + j], v = x[i + j + 4U];
                const double a = static_cast<double>(fabsf(u)), b = static_cast<double>(fabsf(v));
                const unsigned code = F::nearest(a, b, scale);
                const int lx = F::level_x(code), ly = F::level_y(code);
                norm += static_cast<unsigned>(lx * lx + ly * ly);
                dot += a * lx + b * ly;
                F::place(trial.words, i / 8U, j, F::with_signs(code, u < 0.0F, v < 0.0F));
            }
        }
        const double e = scale * (scale * norm - 2.0 * dot);
        if (e < error) {
            error = e;
            best = trial.scale ? trial : PackedGroup{};
        }
        target = dot / (norm * static_cast<double>(rl::kUnit));
    }
}

// Body::quantize. Returns kOk, kNonFinite or kOverflow.
template <class F>
__device__ int quantize(const float* source, PackedGroup& out) {
    float x[rl::kGroup];
#pragma unroll
    for (unsigned i = 0U; i < rl::kGroup; ++i) x[i] = rl::negative(i) ? -source[i] : source[i];
    fwht64(x);
    double energy = 0.0, peak = 0.0;
    for (unsigned i = 0U; i < rl::kGroup; ++i) {
        const double v = static_cast<double>(x[i]);
        if (!isfinite(v)) return kNonFinite;
        energy += v * v;
        peak = fmax(peak, fabs(v));
    }
    out = PackedGroup{};
    if (energy == 0.0) return kOk;
    double error = CUDART_INF;
    const double rms = sqrt(energy / rl::kGroup);
    refine<F>(x, rms * F::kSeedRms, out, error);
    refine<F>(x, peak * F::kSeedPeak, out, error);
    refine<F>(x, rms * (peak < 1.5 * rms ? F::kSeedFlat : F::kSeedTail), out, error);
    return isfinite(error) ? kOk : kOverflow;
}

// One slab: `slab_rows` rows starting at a multiple of the tile row span, written to the slab's own tiles.
template <class F>
__global__ void pack_slab(const float* source, unsigned slab_rows, unsigned rows, unsigned columns,
                          std::uint8_t* tiles, int* status) {
    const typename F::Shape shape{rows, columns, 1U};
    const unsigned groups = shape.groups();
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= std::size_t{slab_rows} * groups) return;
    const auto row = static_cast<unsigned>(index / groups), g = static_cast<unsigned>(index % groups);

    PackedGroup group{};
    if (const int s = quantize<F>(source + index * rl::kGroup, group); s != kOk) {
        atomicMax(status, s);
        return;
    }

    const unsigned l = shape.lanes(), n = rl::kLanes / l;
    const std::size_t tile = std::size_t{row / n} * (groups / l) + g / l;
    const unsigned lane = (row % n) * l + g % l;
    std::uint8_t* t = tiles + tile * F::kTileBytes;
    for (unsigned w = 0U; w < F::kWords; ++w)
        for (unsigned b = 0U; b < 4U; ++b) t[F::word_offset(lane, w) + b] = static_cast<std::uint8_t>(group.words[w] >> (8U * b));
    const unsigned value = 2U * group.scale | lane_tag<F>(rows, columns, lane);
    t[F::kScaleOffset + 2U * lane] = static_cast<std::uint8_t>(value);
    t[F::kScaleOffset + 2U * lane + 1U] = static_cast<std::uint8_t>(value >> 8U);
}

// Owns every device resource of one call and restores the caller's device.
struct Session {
    int saved = -1;
    void* source[2]{};
    void* tiles[2]{};
    int* status = nullptr;
    cudaStream_t streams[2]{};
    ~Session() {
        for (unsigned i = 0; i < 2U; ++i) {
            if (streams[i]) (void)cudaStreamDestroy(streams[i]);
            if (source[i]) (void)cudaFree(source[i]);
            if (tiles[i]) (void)cudaFree(tiles[i]);
        }
        if (status) (void)cudaFree(status);
        if (saved >= 0) (void)cudaSetDevice(saved);
    }
};

bool ok(cudaError_t status, const char* what, std::string& detail) {
    if (status == cudaSuccess) return true;
    detail = std::string(what) + ": " + cudaGetErrorString(status);
    return false;
}

template <class F>
int code(std::span<const float> w, std::uint32_t rows, std::uint32_t columns, const PairCoderOptions& options,
         PairCoderResult& out, std::string& detail) {
    const typename F::Shape shape{rows, columns, 1U};
    int count = 0;
    if (!ok(cudaGetDeviceCount(&count), "cudaGetDeviceCount", detail)) return -1;
    if (options.device < 0 || options.device >= count) {
        detail = "device " + std::to_string(options.device) + " out of range (" + std::to_string(count) + " devices)";
        return -1;
    }
    Session s;
    int saved = 0;
    if (!ok(cudaGetDevice(&saved), "cudaGetDevice", detail)) return -1;
    s.saved = saved;
    if (!ok(cudaSetDevice(options.device), "cudaSetDevice", detail)) return -1;

    // A slab is whole tile rows (n rows share the tiles of their groups), so its tiles are one contiguous range.
    const unsigned groups = shape.groups(), l = shape.lanes(), n = rl::kLanes / l;
    const std::size_t row_bytes = std::size_t{columns} * sizeof(float);
    const std::size_t budget_rows = std::max<std::size_t>(options.max_chunk_bytes / row_bytes / n, 1U) * n;
    const auto slab_rows = static_cast<unsigned>(std::min<std::size_t>(budget_rows, rows));
    const std::size_t slab_tile_bytes = std::size_t{slab_rows} / n * (groups / l) * F::kTileBytes;
    const std::size_t slab_source_bytes = std::size_t{slab_rows} * row_bytes;
    const unsigned buffers = slab_rows < rows ? 2U : 1U;

    out.payload.assign(shape.bytes(), 0U);
    out.chunks = 0;
    out.peak_device_bytes = buffers * (slab_source_bytes + slab_tile_bytes) + sizeof(int);
    for (unsigned i = 0; i < buffers; ++i) {
        if (!ok(cudaStreamCreateWithFlags(&s.streams[i], cudaStreamNonBlocking), "cudaStreamCreate", detail) ||
            !ok(cudaMalloc(&s.source[i], slab_source_bytes), "cudaMalloc(source)", detail) ||
            !ok(cudaMalloc(&s.tiles[i], slab_tile_bytes), "cudaMalloc(tiles)", detail))
            return -1;
    }
    if (!ok(cudaMalloc(reinterpret_cast<void**>(&s.status), sizeof(int)), "cudaMalloc(status)", detail) ||
        !ok(cudaMemset(s.status, 0, sizeof(int)), "cudaMemset(status)", detail))
        return -1;

    // Ping-pong: stream order makes slab i+2 wait for the tiles download of slab i on the same buffer.
    constexpr unsigned kBlock = 128U;
    std::size_t tile_offset = 0;
    for (unsigned first = 0, i = 0; first < rows; first += slab_rows, ++i) {
        const unsigned b = i % buffers, count_rows = std::min(slab_rows, rows - first);
        const std::size_t source_bytes = std::size_t{count_rows} * row_bytes;
        const std::size_t tile_bytes = std::size_t{count_rows} / n * (groups / l) * F::kTileBytes;
        const std::size_t threads = std::size_t{count_rows} * groups;
        const auto grid = static_cast<unsigned>((threads + kBlock - 1U) / kBlock);
        cudaStream_t stream = s.streams[b];
        if (!ok(cudaMemcpyAsync(s.source[b], w.data() + std::size_t{first} * columns, source_bytes, cudaMemcpyHostToDevice, stream),
                "cudaMemcpyAsync(source)", detail))
            return -1;
        pack_slab<F><<<grid, kBlock, 0, stream>>>(static_cast<const float*>(s.source[b]), count_rows, rows, columns,
                                               static_cast<std::uint8_t*>(s.tiles[b]), s.status);
        if (!ok(cudaGetLastError(), "pack_slab launch", detail) ||
            !ok(cudaMemcpyAsync(out.payload.data() + tile_offset, s.tiles[b], tile_bytes, cudaMemcpyDeviceToHost, stream),
                "cudaMemcpyAsync(tiles)", detail))
            return -1;
        tile_offset += tile_bytes;
        ++out.chunks;
    }
    for (unsigned i = 0; i < buffers; ++i)
        if (!ok(cudaStreamSynchronize(s.streams[i]), "pack_slab", detail)) return -1;
    int status = 0;
    if (!ok(cudaMemcpy(&status, s.status, sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy(status)", detail)) return -1;
    if (status != kOk) out.payload.clear();
    return status;
}

}  // namespace

int code_pair_matrix_cuda(unsigned bits, std::span<const float> w, std::uint32_t rows, std::uint32_t columns,
                          const PairCoderOptions& options, PairCoderResult& out, std::string& detail) {
    return bits == 275U ? code<Coder275>(w, rows, columns, options, out, detail)
                        : code<Coder325>(w, rows, columns, options, out, detail);
}

}  // namespace strix::weight::rot_lut::cuda_pack
