// The H64 pair formats on the CUDA pair coders (src/cuda/core/rot_lut_pair_coder.cuh): rot-lut325-h64-pair-v1 and
// rot-lut275-h64-pair-v1 as device format traits, and the entry points of src/weight/rot_lut_pack_cuda_device.hpp.
//   plain        a bitwise port of the formats' quantize and pack (FP32 signs + ascending-stride H64, FP64 scale
//                search compiled with --fmad=false, the same seeds, refinement steps and tie rules), streamed in slabs
//                of whole tile rows, with the FP64 error sums of the decoded weights of every row;
//   calibrated   pair_calib::code_rows of strix/weight/host_rot_lut_pair_calib.hpp, the same codes and the same
//                per-row numbers.
// A further pair format adds its trait here (codebook, nearest rule, seeds and the code bytes of a lane) and a case
// in the two dispatches; the bodies are shared.
#include "cuda/core/rot_lut_pair_coder.cuh"
#include "strix/core/rot_lut225.hpp"
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut325.hpp"

#include <array>

namespace strix::weight::rot_lut::cuda_pack {
namespace {

namespace r325 = strix::core::rot_lut325;
namespace r275 = strix::core::rot_lut275;
namespace r225 = strix::core::rot_lut225;
namespace pd = pair_device;

template <std::size_t N>
constexpr bool same_levels(const std::array<int, N>& device, const std::array<std::int8_t, N>& host) {
    for (std::size_t i = 0; i < N; ++i)
        if (device[i] != host[i]) return false;
    return true;
}

// r325::kX / r325::kY in constant memory, checked against the format's own tables at compile time.
#define STRIX_R325_LEVELS_X 11, 53, -11, -53, 29, 87, -29, -87, 12, 40, -12, -40, 72, 119, -72, -119
#define STRIX_R325_LEVELS_Y 34, 35, 12, 13, 89, 124, 60, 64, -34, -35, -12, -13, -89, -124, -60, -64
__constant__ int kX325[16]{STRIX_R325_LEVELS_X};
__constant__ int kY325[16]{STRIX_R325_LEVELS_Y};
static_assert(same_levels<16>({STRIX_R325_LEVELS_X}, r325::kX) && same_levels<16>({STRIX_R325_LEVELS_Y}, r325::kY));
#undef STRIX_R325_LEVELS_X
#undef STRIX_R325_LEVELS_Y

// r275::kX / r275::kY (all 16 signed levels: a signed code reads them through its nibble and mask bit).
#define STRIX_R275_LEVELS_X 17, 19, 21, 39, 54, 58, 106, 109, -17, -19, -21, -39, -54, -58, -106, -109
#define STRIX_R275_LEVELS_Y 14, 44, 81, 127, 18, 58, 88, 24, -14, -44, -81, -127, -18, -58, -88, -24
__constant__ int kX275[16]{STRIX_R275_LEVELS_X};
__constant__ int kY275[16]{STRIX_R275_LEVELS_Y};
static_assert(same_levels<16>({STRIX_R275_LEVELS_X}, r275::kX) && same_levels<16>({STRIX_R275_LEVELS_Y}, r275::kY));
#undef STRIX_R275_LEVELS_X
#undef STRIX_R275_LEVELS_Y

// r225::kX / r225::kY (8 signed levels per coordinate: nibble = (sign_x << 3) | (sign_y << 2) | mag_pair).
#define STRIX_R225_LEVELS_X 26, 30, 59, 102, -26, -30, -59, -102
#define STRIX_R225_LEVELS_Y 26, 72, 127, 39, -26, -72, -127, -39
__constant__ int kX225[8]{STRIX_R225_LEVELS_X};
__constant__ int kY225[8]{STRIX_R225_LEVELS_Y};
static_assert(same_levels<8>({STRIX_R225_LEVELS_X}, r225::kX) && same_levels<8>({STRIX_R225_LEVELS_Y}, r225::kY));
#undef STRIX_R225_LEVELS_X
#undef STRIX_R225_LEVELS_Y

__device__ constexpr unsigned word_offset325(unsigned lane, unsigned word) {
    return word < 4U ? 16U * lane + 4U * word : 16U * r325::kLanes + 8U * lane + 4U * (word - 4U);
}

// The 3.25-bit format as the device bodies read it (the host's is r325::PairCodebook, src/core/rot_lut325.cpp).
struct Device325 {
    static constexpr unsigned kPairCodes = r325::kPairCodes, kTileBytes = r325::kTileBytes, kScaleOffset = r325::kScaleOffset;
    static constexpr unsigned kMagic = r325::kMagic;
    static constexpr double kSeedRms = r325::PairCodebook::kSeedRms, kSeedPeak = r325::PairCodebook::kSeedPeak,
                            kSeedFlat = r325::PairCodebook::kSeedFlat, kSeedTail = r325::PairCodebook::kSeedTail;

    __device__ static int level_x(unsigned code) { return kX325[code & 15U]; }
    __device__ static int level_y(unsigned code) { return kY325[code >> 2U]; }
    __device__ static unsigned with_signs(unsigned code, bool x_negative, bool y_negative) {
        return code | (x_negative ? 2U : 0U) | (y_negative ? 32U : 0U);
    }
    // Four subgrids, two binary decisions per coordinate in each (the host's nearest, the same comparisons).
    __device__ static unsigned nearest(double a, double b, double scale) {
        unsigned code = 0U;
        double distance = CUDART_INF;
        for (unsigned c = 0U; c < 4U; ++c) {
            const unsigned ix = 4U * c + static_cast<unsigned>(2.0 * a > scale * (kX325[4U * c] + kX325[4U * c + 1U]));
            const unsigned iy = c + 4U * static_cast<unsigned>(2.0 * b > scale * (kY325[c] + kY325[c + 4U]));
            const double dx = a - scale * kX325[ix], dy = b - scale * kY325[iy];
            const double d = dx * dx + dy * dy;
            if (d < distance) {
                distance = d;
                code = ix | (iy << 2U);
            }
        }
        return code;
    }
    // PairCodebook::encode then store: strips 0..2 of a half in the low six bits of one word each, the fourth strip in
    // the two high bits of the same bytes of all three.
    __device__ static void store(std::uint8_t* tile, unsigned lane, const pd::Codes& group) {
        unsigned words[6]{};
        if (group.scale) {
            for (unsigned strip = 0U; strip < 8U; ++strip)
                for (unsigned j = 0U; j < 4U; ++j) {
                    const unsigned code = group.code[4U * strip + j] & 63U, base = strip / 4U * 3U, s = strip % 4U;
                    if (s < 3U) {
                        words[base + s] |= code << (8U * j);
                    } else {
                        for (unsigned w = 0U; w < 3U; ++w) words[base + w] |= ((code >> (2U * w)) & 3U) << (8U * j + 6U);
                    }
                }
        }
        for (unsigned w = 0U; w < 6U; ++w)
            for (unsigned b = 0U; b < 4U; ++b) tile[word_offset325(lane, w) + b] = static_cast<std::uint8_t>(words[w] >> (8U * b));
    }
};

// The 2.75-bit format as the device bodies read it (the host's is r275::PairCodebook, src/core/rot_lut275.cpp). A
// code is nibble | mask bit << 4: the nibble selects the first coordinate (bit 3 its sign), the mask bit says that the
// two signs differ.
struct Device275 {
    static constexpr unsigned kPairCodes = r275::kPairCodes, kTileBytes = r275::kTileBytes, kScaleOffset = r275::kScaleOffset;
    static constexpr unsigned kMagic = r275::kMagic;
    static constexpr double kSeedRms = r275::PairCodebook::kSeedRms, kSeedPeak = r275::PairCodebook::kSeedPeak,
                            kSeedFlat = r275::PairCodebook::kSeedFlat, kSeedTail = r275::PairCodebook::kSeedTail;

    __device__ static int level_x(unsigned code) { return kX275[code & 15U]; }
    __device__ static int level_y(unsigned code) { return kY275[(code & 15U) ^ ((code >> 1U) & 8U)]; }
    __device__ static unsigned with_signs(unsigned code, bool x_negative, bool y_negative) {
        return code | (x_negative ? 8U : 0U) | (x_negative != y_negative ? 16U : 0U);
    }
    // The eight magnitude points, the lowest index on ties (the host's nearest, the same comparisons).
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
    // PairCodebook::encode then store: pair 4 * strip + j in the nibble of byte j of word strip / 2 (low nibble for an
    // even strip) and its mask bit in bit `strip` of byte j of the mask word.
    __device__ static void store(std::uint8_t* tile, unsigned lane, const pd::Codes& group) {
        unsigned words[4]{}, mask = 0U;
        if (group.scale) {
            for (unsigned strip = 0U; strip < 8U; ++strip)
                for (unsigned j = 0U; j < 4U; ++j) {
                    const unsigned code = group.code[4U * strip + j];
                    words[strip / 2U] |= (code & 15U) << (8U * j + 4U * (strip & 1U));
                    mask |= ((code >> 4U) & 1U) << (8U * j + strip);
                }
        }
        for (unsigned w = 0U; w < 4U; ++w)
            for (unsigned b = 0U; b < 4U; ++b)
                tile[r275::kNibbleBytes * lane + 4U * w + b] = static_cast<std::uint8_t>(words[w] >> (8U * b));
        for (unsigned b = 0U; b < 4U; ++b) tile[r275::kMaskOffset + r275::kMaskBytes * lane + b] = static_cast<std::uint8_t>(mask >> (8U * b));
    }
};

// The 2.25-bit format as the device bodies read it (the host's is r225::PairCodebook, strix/core/rot_lut225.hpp).
// One nibble per pair (no mask plane): sign_x = bit 3, sign_y = bit 2, mag_pair = bits 0..1.
struct Device225 {
    static constexpr unsigned kPairCodes = r225::kPairCodes, kTileBytes = r225::kTileBytes, kScaleOffset = r225::kScaleOffset;
    static constexpr unsigned kMagic = r225::kMagic;
    static constexpr double kSeedRms = r225::PairCodebook::kSeedRms, kSeedPeak = r225::PairCodebook::kSeedPeak,
                            kSeedFlat = r225::PairCodebook::kSeedFlat, kSeedTail = r225::PairCodebook::kSeedTail;

    __device__ static int level_x(unsigned code) { return kX225[((code >> 1U) & 4U) | (code & 3U)]; }
    __device__ static int level_y(unsigned code) { return kY225[code & 7U]; }
    __device__ static unsigned with_signs(unsigned code, bool x_negative, bool y_negative) {
        return (code & 3U) | (x_negative ? 8U : 0U) | (y_negative ? 4U : 0U);
    }
    __device__ static unsigned nearest(double a, double b, double scale) {
        unsigned code = 0U;
        double distance = CUDART_INF;
        for (unsigned c = 0U; c < 4U; ++c) {
            const double dx = a - scale * kX225[c], dy = b - scale * kY225[c];
            const double d = dx * dx + dy * dy;
            if (d < distance) {
                distance = d;
                code = c;
            }
        }
        return code;
    }
    __device__ static void store(std::uint8_t* tile, unsigned lane, const pd::Codes& group) {
        unsigned words[4]{};
        if (group.scale) {
            for (unsigned strip = 0U; strip < 8U; ++strip)
                for (unsigned j = 0U; j < 4U; ++j) {
                    const unsigned code = group.code[4U * strip + j] & 15U;
                    words[strip / 2U] |= code << (8U * j + 4U * (strip & 1U));
                }
        }
        for (unsigned w = 0U; w < 4U; ++w)
            for (unsigned b = 0U; b < 4U; ++b)
                tile[r225::kNibbleBytes * lane + 4U * w + b] = static_cast<std::uint8_t>(words[w] >> (8U * b));
    }
};

}  // namespace

namespace device {

int code_plain(PairFormat format, const PlainRequest& request, PlainResult& out, std::string& detail) {
    switch (format) {
    case PairFormat::rot_lut325: return pd::run_plain<Device325>(request, out, detail);
    case PairFormat::rot_lut275: return pd::run_plain<Device275>(request, out, detail);
    case PairFormat::rot_lut225: return pd::run_plain<Device225>(request, out, detail);
    }
    detail = "unknown pair format";
    return kDeviceError;
}

int calib_open(int device_index, CalibSession*& session, std::string& detail) {
    session = nullptr;
    pd::DeviceScope scope;
    if (!scope.enter(device_index, detail)) return kDeviceError;
    auto* s = new CalibSession;
    s->device = device_index;
    if (!pd::ok(cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking), "cudaStreamCreate", detail)) {
        delete s;
        return kDeviceError;
    }
    session = s;
    return kOk;
}

void calib_close(CalibSession* session) noexcept {
    if (!session) return;
    int saved = -1;
    if (cudaGetDevice(&saved) == cudaSuccess) (void)cudaSetDevice(session->device);
    delete session;
    if (saved >= 0) (void)cudaSetDevice(saved);
}

int calib_bind_factor(CalibSession* s, std::size_t k, const double* h, const double* u, const double* v, const double* m,
                      const std::uint32_t* group_order, std::string& detail) {
    pd::DeviceScope scope;
    if (!scope.enter(s->device, detail)) return kDeviceError;
    const std::size_t groups = k / pd::kGroup;
    const std::size_t square = k * k * sizeof(double), blocks = groups * pd::kGroup * pd::kGroup * sizeof(double);
    s->k = 0;
    s->has_group_order = false;
    if (!s->h.reserve(square, detail) || !s->u.reserve(square, detail) || !s->v.reserve(blocks, detail) || !s->m.reserve(blocks, detail) ||
        !pd::ok(cudaMemcpy(s->h.p, h, square, cudaMemcpyHostToDevice), "cudaMemcpy(h)", detail) ||
        !pd::ok(cudaMemcpy(s->u.p, u, square, cudaMemcpyHostToDevice), "cudaMemcpy(u)", detail) ||
        !pd::ok(cudaMemcpy(s->v.p, v, blocks, cudaMemcpyHostToDevice), "cudaMemcpy(v)", detail) ||
        !pd::ok(cudaMemcpy(s->m.p, m, blocks, cudaMemcpyHostToDevice), "cudaMemcpy(m)", detail))
        return kDeviceError;
    if (group_order) {
        if (!s->group_order.reserve(groups * sizeof(std::uint32_t), detail) ||
            !pd::ok(cudaMemcpy(s->group_order.p, group_order, groups * sizeof(std::uint32_t), cudaMemcpyHostToDevice),
                    "cudaMemcpy(group_order)", detail))
            return kDeviceError;
        s->has_group_order = true;
    }
    s->k = k;
    return kOk;
}

int calib_code(CalibSession* s, PairFormat format, const CalibRequest& request, CalibResult& out, std::string& detail) {
    pd::DeviceScope scope;
    if (!scope.enter(s->device, detail)) return kDeviceError;
    if (s->k == 0U) {
        detail = "no factor bound";
        return kDeviceError;
    }
    switch (format) {
    case PairFormat::rot_lut325: return pd::run_calib<Device325>(*s, request, out, detail);
    case PairFormat::rot_lut275: return pd::run_calib<Device275>(*s, request, out, detail);
    case PairFormat::rot_lut225: return pd::run_calib<Device225>(*s, request, out, detail);
    }
    detail = "unknown pair format";
    return kDeviceError;
}

}  // namespace device
}  // namespace strix::weight::rot_lut::cuda_pack
