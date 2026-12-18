// Plain coder of the H64 pair formats on HIP (strix/weight/rot_lut_pack_hip.hpp). One group of 64 weights is coded
// by 32 lanes, one pair per lane (lane p holds coefficients first(p) and first(p) + 4), through the host search itself
// (strix/core/rot_lut_pair_fit.hpp: search and pair_term, instantiated over the format's codebook) with a lane group
// policy whose FP64 sums are formed in the host's order: every lane adds the 64 energy terms, the 32 dot terms of a
// scale and the 64 error terms of the decoded group in ascending order from 0 (broadcast shuffles), so all lanes hold
// the host's values and take the host's branches. The H64 butterflies are elementwise per stage, so spreading them
// over lanes (shuffles at strides 1, 2, 8, 16, 32, in lane at stride 4) gives the host's bits. Compiled with
// -ffp-contract=off -fno-fast-math and IEEE denormals: the payload is the CPU payload byte for byte, and the error and
// energy of every group are the host's (build::pair_coded_matrix_of).
// A second kernel adds the groups of each row in order, so the host reads 16 bytes per row instead of decoding the
// matrix again. The source streams through the device in slabs of whole tile rows (PairCoderOptions::max_chunk_bytes),
// ping-pong on two streams, so device memory is bounded independently of the matrix size.
#include "strix/core/rot_lut225.hpp"
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut325.hpp"
#include "strix/core/rot_lut_pair_fit.hpp"
#include "strix/weight/rot_lut_pack_device.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace strix::weight::rot_lut::hip_pack {
namespace {

namespace pair = core::rot_lut_pair;
namespace fit = pair::fit;

constexpr unsigned kBlock = 128U;  // four groups per block
constexpr int kWidth = 32;         // lanes of one group: a wave32, or half a wave64
static_assert(pair::kPairs == static_cast<unsigned>(kWidth));
constexpr unsigned long long kNoFailure = ~0ULL;

struct Slab {
    const float* source;          // slab_rows x columns, the slab's own rows
    unsigned slab_rows, first_row, rows, columns;
    std::uint8_t* tiles;          // the slab's tiles (its first row is a multiple of the tile row span)
    double* group_sums;           // [slab_rows * groups][error, energy]
    double* row_sums;             // [slab_rows][error, energy]
    unsigned long long* failure;  // min over failing groups of (matrix group index << 2 | fit::Status)
};

// Coefficient i of the group (lane 4 * (i / 8) + i % 4, slot u for i % 8 < 4, else v) on every lane of the group.
__device__ inline double element(double u, double v, unsigned i) {
    return __shfl(i % 8U < 4U ? u : v, static_cast<int>(4U * (i / 8U) + i % 4U), kWidth);
}

// The ascending-stride H64 butterfly times 0.125 (core/hadamard_reference.hpp) on the coefficients
// (u, v) = (first(lane), first(lane) + 4).
__device__ inline void across(unsigned lane, float& x, unsigned mask) {
    const float other = __shfl_xor(x, static_cast<int>(mask), kWidth);
    x = (lane & mask) == 0U ? x + other : other - x;  // left + right, left - right
}
__device__ inline void fwht64(unsigned lane, float& u, float& v) {
    across(lane, u, 1U), across(lane, v, 1U);  // stride 1
    across(lane, u, 2U), across(lane, v, 2U);  // stride 2
    const float left = u, right = v;           // stride 4
    u = left + right;
    v = left - right;
    for (unsigned mask = 4U; mask < 32U; mask *= 2U) across(lane, u, mask), across(lane, v, mask);  // stride 8, 16, 32
    u *= 0.125F;
    v *= 0.125F;
}

// fit::search's group policy over the 32 lanes of one group.
template <class F>
struct Lanes {
    float u, v;  // rotated coefficients first(lane) and first(lane) + 4
    unsigned trial = 0, best = 0;

    __device__ bool stats(double& energy, double& peak) const {
        const unsigned long long nonfinite = __ballot(!isfinite(u) || !isfinite(v));
        const unsigned base = (threadIdx.x % static_cast<unsigned>(warpSize)) & ~31U;
        if (((nonfinite >> base) & 0xffffffffULL) != 0U) return false;
        for (unsigned i = 0; i < pair::kGroup; ++i) {
            const double x = element(static_cast<double>(u), static_cast<double>(v), i);
            energy += x * x;
        }
        double m = fmax(fabs(static_cast<double>(u)), fabs(static_cast<double>(v)));  // max is exact in any order
        for (int mask = 1; mask < kWidth; mask *= 2) m = fmax(m, __shfl_xor(m, mask, kWidth));
        peak = m;
        return true;
    }
    __device__ void evaluate(double scale, double& dot, unsigned& norm) {
        const fit::PairTerm t = fit::pair_term<F>(u, v, scale);
        trial = t.code;
        int n = static_cast<int>(t.norm);  // integer: any order
        for (int mask = 1; mask < kWidth; mask *= 2) n += __shfl_xor(n, mask, kWidth);
        norm += static_cast<unsigned>(n);
        for (int p = 0; p < kWidth; ++p) dot += __shfl(t.dot, p, kWidth);
    }
    __device__ void keep(bool zero) { best = zero ? 0U : trial; }
};

template <class F>
__global__ __launch_bounds__(kBlock) void code_slab(Slab s) {
    const unsigned groups = s.columns / pair::kGroup;
    const std::size_t thread = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const std::size_t index = thread / pair::kPairs;  // the group of this lane
    if (index >= std::size_t{s.slab_rows} * groups) return;  // the lanes of a group leave together
    const auto lane = static_cast<unsigned>(thread % pair::kPairs);
    const auto row = static_cast<unsigned>(index / groups), g = static_cast<unsigned>(index % groups);
    const float* source = s.source + index * pair::kGroup;
    const unsigned at = fit::first(lane);
    const float wu = source[at], wv = source[at + 4U];

    // rot_lut_pair::rotate: signs, then H64.
    Lanes<F> group{pair::negative(at) ? -wu : wu, pair::negative(at + 4U) ? -wv : wv};
    fwht64(lane, group.u, group.v);
    std::uint16_t scale = 0;
    if (const fit::Status status = fit::search<F>(group, scale); status != fit::Status::ok) {
        if (lane == 0U) {
            const auto key = ((static_cast<unsigned long long>(s.first_row + row) * groups + g) << 2U) | static_cast<unsigned>(status);
            atomicMin(s.failure, key);
        }
        return;
    }

    // rot_lut_pair Body::put on the slab's tiles: the codes of every lane, then lane 0 writes the group.
    pair::Pairs pairs{};
    pairs.scale = scale;
    for (int p = 0; p < kWidth; ++p)
        pairs.code[static_cast<unsigned>(p)] = static_cast<std::uint8_t>(__shfl(static_cast<int>(group.best), p, kWidth));
    if (lane == 0U) {
        const unsigned l = typename F::Shape{s.rows, s.columns, 1U}.lanes(), n = pair::kLanes / l;
        const std::size_t tile = std::size_t{row / n} * (groups / l) + g / l;
        const unsigned tile_lane = (row % n) * l + g % l;
        std::uint8_t* t = s.tiles + tile * F::kTileBytes;
        F::store(t, tile_lane, F::encode(pairs));
        const unsigned field = 2U * scale | fit::lane_tag(F::kMagic, s.rows, s.columns, 1U, tile_lane);
        t[F::kScaleOffset + 2U * tile_lane] = static_cast<std::uint8_t>(field);
        t[F::kScaleOffset + 2U * tile_lane + 1U] = static_cast<std::uint8_t>(field >> 8U);
    }

    // The stored group decoded in the source basis (unpack_rotated, then H64 and signs) and its FP64 error terms.
    const float step = weight::ieee_half::decode(scale) * pair::kUnit;
    float du = fit::decoded(step, F::level_x(group.best)), dv = fit::decoded(step, F::level_y(group.best));
    fwht64(lane, du, dv);
    if (pair::negative(at)) du = -du;
    if (pair::negative(at + 4U)) dv = -dv;
    const double xu = wu, xv = wv;
    const double eu = static_cast<double>(du) - xu, ev = static_cast<double>(dv) - xv;
    fit::GroupError e;
    for (unsigned i = 0; i < pair::kGroup; ++i) {
        e.error += element(eu * eu, ev * ev, i);
        e.energy += element(xu * xu, xv * xv, i);
    }
    if (lane == 0U) {
        s.group_sums[2U * index] = e.error;
        s.group_sums[2U * index + 1U] = e.energy;
    }
}

// The groups of one row added in order (build::pair_coded_matrix_of's order).
__global__ __launch_bounds__(kBlock) void row_sums(Slab s) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= s.slab_rows) return;
    const unsigned groups = s.columns / pair::kGroup;
    const double* g = s.group_sums + 2U * std::size_t{row} * groups;
    double error = 0, energy = 0;
    for (unsigned i = 0; i < groups; ++i) {
        error += g[2U * i];
        energy += g[2U * i + 1U];
    }
    s.row_sums[2U * row] = error;
    s.row_sums[2U * row + 1U] = energy;
}

// Owns every device resource of one call and restores the caller's device, on every return path. Pending copies
// finish before any buffer is released.
struct Session {
    int saved = -1;
    void* buffers[2][4]{};  // source, tiles, group sums, row sums
    unsigned long long* failure = nullptr;
    hipStream_t streams[2]{};
    Session() = default;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session() {
        for (unsigned i = 0; i < 2U; ++i)
            if (streams[i]) (void)hipStreamSynchronize(streams[i]);
        for (unsigned i = 0; i < 2U; ++i) {
            if (streams[i]) (void)hipStreamDestroy(streams[i]);
            for (void* p : buffers[i])
                if (p) (void)hipFree(p);
        }
        if (failure) (void)hipFree(failure);
        if (saved >= 0) (void)hipSetDevice(saved);
    }
};

bool ok(hipError_t status, const char* what, std::string& detail) {
    if (status == hipSuccess) return true;
    detail = std::string(what) + ": " + hipGetErrorString(status);
    return false;
}

}  // namespace

// Returns 0 on success, 1 (fit::Status::nonfinite) or 2 (overflow) for the first failing group in [row, group]
// order, -1 for a device failure (detail holds the HIP error). The shape was checked by the caller.
template <class F>
int code_pairs(std::span<const float> w, unsigned rows, unsigned columns, const device_pack::PairCoderOptions& options,
               device_pack::PairCoderResult& out, std::string& detail) {
    const typename F::Shape shape{rows, columns, 1U};
    // A slab is whole tile rows (n rows share the tiles of their groups), so its tiles are one contiguous range.
    const unsigned groups = shape.groups(), l = shape.lanes(), n = pair::kLanes / l;
    const std::size_t row_bytes = std::size_t{columns} * sizeof(float);
    const std::size_t budget_rows = std::max<std::size_t>(options.max_chunk_bytes / row_bytes / n, 1U) * n;
    const auto slab_rows = static_cast<unsigned>(std::min<std::size_t>(budget_rows, rows));
    const std::size_t bytes[4]{std::size_t{slab_rows} * row_bytes, std::size_t{slab_rows} / n * (groups / l) * F::kTileBytes,
                               std::size_t{slab_rows} * groups * 2U * sizeof(double), std::size_t{slab_rows} * 2U * sizeof(double)};
    const unsigned buffers = slab_rows < rows ? 2U : 1U;
    out = device_pack::PairCoderResult{};
    out.payload.assign(shape.bytes(), 0U);
    std::vector<double> sums(std::size_t{rows} * 2U);  // outlives the session: copies into it finish first

    int count = 0;
    if (!ok(hipGetDeviceCount(&count), "hipGetDeviceCount", detail)) return -1;
    if (options.device < 0 || options.device >= count) {
        detail = "device " + std::to_string(options.device) + " out of range (" + std::to_string(count) + " devices)";
        return -1;
    }
    Session s;
    int saved = 0;
    if (!ok(hipGetDevice(&saved), "hipGetDevice", detail)) return -1;
    s.saved = saved;
    if (!ok(hipSetDevice(options.device), "hipSetDevice", detail)) return -1;

    out.peak_device_bytes = sizeof(unsigned long long);
    for (unsigned i = 0; i < buffers; ++i) {
        if (!ok(hipStreamCreateWithFlags(&s.streams[i], hipStreamNonBlocking), "hipStreamCreate", detail)) return -1;
        for (unsigned k = 0; k < 4U; ++k) {
            if (!ok(hipMalloc(&s.buffers[i][k], bytes[k]), "hipMalloc", detail)) return -1;
            out.peak_device_bytes += bytes[k];
        }
    }
    if (!ok(hipMalloc(reinterpret_cast<void**>(&s.failure), sizeof(unsigned long long)), "hipMalloc(failure)", detail) ||
        !ok(hipMemset(s.failure, 0xff, sizeof(unsigned long long)), "hipMemset(failure)", detail))
        return -1;

    // Ping-pong: stream order makes slab i+2 wait for the downloads of slab i on the same buffers.
    std::size_t tile_offset = 0;
    for (unsigned first = 0, i = 0; first < rows; first += slab_rows, ++i) {
        const unsigned b = i % buffers, slab = std::min(slab_rows, rows - first);
        const std::size_t tile_bytes = std::size_t{slab} / n * (groups / l) * F::kTileBytes;
        const Slab args{static_cast<const float*>(s.buffers[b][0]), slab, first, rows, columns,
                        static_cast<std::uint8_t*>(s.buffers[b][1]), static_cast<double*>(s.buffers[b][2]),
                        static_cast<double*>(s.buffers[b][3]), s.failure};
        hipStream_t stream = s.streams[b];
        if (!ok(hipMemcpyAsync(s.buffers[b][0], w.data() + std::size_t{first} * columns, std::size_t{slab} * row_bytes,
                               hipMemcpyHostToDevice, stream),
                "hipMemcpyAsync(source)", detail))
            return -1;
        const std::size_t threads = std::size_t{slab} * groups * pair::kPairs;
        code_slab<F><<<static_cast<unsigned>((threads + kBlock - 1U) / kBlock), kBlock, 0, stream>>>(args);
        if (!ok(hipGetLastError(), "code_slab launch", detail)) return -1;
        row_sums<<<(slab + kBlock - 1U) / kBlock, kBlock, 0, stream>>>(args);
        if (!ok(hipGetLastError(), "row_sums launch", detail) ||
            !ok(hipMemcpyAsync(out.payload.data() + tile_offset, args.tiles, tile_bytes, hipMemcpyDeviceToHost, stream),
                "hipMemcpyAsync(tiles)", detail) ||
            !ok(hipMemcpyAsync(sums.data() + 2U * std::size_t{first}, args.row_sums, std::size_t{slab} * 2U * sizeof(double),
                               hipMemcpyDeviceToHost, stream),
                "hipMemcpyAsync(sums)", detail))
            return -1;
        tile_offset += tile_bytes;
        ++out.chunks;
    }
    for (unsigned i = 0; i < buffers; ++i)
        if (!ok(hipStreamSynchronize(s.streams[i]), "code_slab", detail)) return -1;
    unsigned long long failure = kNoFailure;
    if (!ok(hipMemcpy(&failure, s.failure, sizeof(failure), hipMemcpyDeviceToHost), "hipMemcpy(failure)", detail)) return -1;
    if (failure != kNoFailure) {
        out.payload.clear();
        return static_cast<int>(failure & 3U);
    }
    // Rows in order (build::pair_coded_matrix_of's order).
    for (unsigned r = 0; r < rows; ++r) {
        out.weight_error += sums[2U * std::size_t{r}];
        out.weight_energy += sums[2U * std::size_t{r} + 1U];
    }
    out.has_error_sums = true;
    return 0;
}

// One line per H64 pair format.
template int code_pairs<core::rot_lut325::PairCodebook>(std::span<const float>, unsigned, unsigned,
                                                        const device_pack::PairCoderOptions&, device_pack::PairCoderResult&,
                                                        std::string&);
template int code_pairs<core::rot_lut275::PairCodebook>(std::span<const float>, unsigned, unsigned,
                                                        const device_pack::PairCoderOptions&, device_pack::PairCoderResult&,
                                                        std::string&);
template int code_pairs<core::rot_lut225::PairCodebook>(std::span<const float>, unsigned, unsigned,
                                                        const device_pack::PairCoderOptions&, device_pack::PairCoderResult&,
                                                        std::string&);

}  // namespace strix::weight::rot_lut::hip_pack
