// Weight decoders of the GGUF quant types used by the Qwen3.8-Flash-Next builds (UD-Q4_K_XL product file and the GSQ-RCO
// IQ3_S file), for the RTX engine. One source for host and device: every function is `QQ_HD` and keeps the float
// expressions of src/ggml_dequant.cpp (the GGUF reference decoders: same operations, same order, no contraction; the device
// side compiles with --fmad=false), so a device decode equals the host oracle bit for bit
// (tests/cuda/qwen_quant_host_test.cpp checks the host path against ggml_dequant on real rows of both files).
//
// Granularity: a 32-value group. Group g of a row is in block g / (block_elements / 32), sub-group g % (...).
// decode_group(type, block, sub, out[32]) writes the 32 values of that sub-group.
#pragma once

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define QQ_HD __host__ __device__ __forceinline__
#else
#define QQ_HD inline
#endif

namespace strix::cuda::quant {

enum : std::uint32_t {
    t_f32 = 0, t_f16 = 1, t_q4_0 = 2, t_q5_0 = 6, t_q5_1 = 7, t_q8_0 = 8, t_q2_k = 10, t_q3_k = 11, t_q4_k = 12,
    t_q5_k = 13, t_q6_k = 14, t_iq2_xxs = 16, t_iq3_xxs = 18, t_iq4_nl = 20, t_iq3_s = 21, t_iq2_s = 22,
    t_iq4_xs = 23, t_bf16 = 30, t_q2_0 = 42,
};

struct Geometry { std::uint32_t block_elements, block_bytes; };
// {0, 0} for a type these decoders do not cover.
QQ_HD Geometry geometry(std::uint32_t t) {
    switch (t) {
    case t_f32: return {32, 128};
    case t_f16: case t_bf16: return {32, 64};
    case t_q4_0: case t_iq4_nl: return {32, 18};
    case t_q5_0: return {32, 22};
    case t_q5_1: return {32, 24};
    case t_q8_0: return {32, 34};
    case t_q2_0: return {64, 18};
    case t_q2_k: return {256, 84};
    case t_q3_k: return {256, 110};
    case t_q4_k: return {256, 144};
    case t_q5_k: return {256, 176};
    case t_q6_k: return {256, 210};
    case t_iq2_xxs: return {256, 66};
    case t_iq4_xs: return {256, 136};
    case t_iq2_s: return {256, 82};
    case t_iq3_xxs: return {256, 98};
    case t_iq3_s: return {256, 110};
    default: return {0, 0};
    }
}

namespace detail {

static constexpr std::uint64_t iq2xxs_grid_h[256] = {
#include "strix/ggml_iq2_xxs_grid.inc"
};
static constexpr std::uint64_t iq2s_grid_h[1024] = {
#include "strix/ggml_iq2_s_grid.inc"
};
static constexpr std::uint32_t iq3xxs_grid_h[256] = {
#include "strix/ggml_iq3_xxs_grid.inc"
};
static constexpr std::uint32_t iq3s_grid_h[512] = {
#include "strix/ggml_iq3_s_grid.inc"
};
static constexpr std::int8_t kvalues_iq4nl_h[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#ifdef __CUDACC__
static __device__ const std::uint64_t iq2xxs_grid_d[256] = {
#include "strix/ggml_iq2_xxs_grid.inc"
};
static __device__ const std::uint64_t iq2s_grid_d[1024] = {
#include "strix/ggml_iq2_s_grid.inc"
};
static __device__ const std::uint32_t iq3xxs_grid_d[256] = {
#include "strix/ggml_iq3_xxs_grid.inc"
};
static __device__ const std::uint32_t iq3s_grid_d[512] = {
#include "strix/ggml_iq3_s_grid.inc"
};
static __device__ const std::int8_t kvalues_iq4nl_d[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#endif


QQ_HD std::uint64_t iq2xxs_grid(unsigned i) {
#ifdef __CUDA_ARCH__
    return iq2xxs_grid_d[i];
#else
    return iq2xxs_grid_h[i];
#endif
}
QQ_HD std::uint64_t iq2s_grid(unsigned i) {
#ifdef __CUDA_ARCH__
    return iq2s_grid_d[i];
#else
    return iq2s_grid_h[i];
#endif
}
QQ_HD std::uint32_t iq3xxs_grid(unsigned i) {
#ifdef __CUDA_ARCH__
    return iq3xxs_grid_d[i];
#else
    return iq3xxs_grid_h[i];
#endif
}
QQ_HD std::uint32_t iq3s_grid(unsigned i) {
#ifdef __CUDA_ARCH__
    return iq3s_grid_d[i];
#else
    return iq3s_grid_h[i];
#endif
}
QQ_HD int kvalue(unsigned i) {
#ifdef __CUDA_ARCH__
    return kvalues_iq4nl_d[i];
#else
    return kvalues_iq4nl_h[i];
#endif
}

QQ_HD std::uint16_t u16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }
QQ_HD std::uint32_t u32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) | (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}
// Exact FP16 -> FP32 (normals, subnormals, inf/NaN), the GGML_FP16_TO_FP32 value, with the oracle's quieted NaN payload.
// Branch-free (selects only), so a decoder that calls it stays one basic block and its loads can be scheduled together:
// exponents 1..30 rebias by an integer add; zero and subnormals are man x 2^-24, exact in FP32 (man < 2^10 converts
// exactly and the power-of-two scaling lands in the FP32 normal range, so FTZ never applies); exp 31 builds inf or the
// quieted NaN. Bit-identical to the former branching form for all 65,536 inputs (tests/cuda/gsq_decode_host_test.cpp).
QQ_HD float fp16(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U, mag = h & 0x7fffU, man = h & 0x3ffU;
    const float tiny = static_cast<float>(static_cast<int>(mag)) * 5.9604644775390625e-8F;  // x 2^-24, used for mag < 0x400
    std::uint32_t tiny_bits;
    std::memcpy(&tiny_bits, &tiny, 4);
    const std::uint32_t special = 0x7f800000U | (man << 13U) | (man != 0U ? 0x00400000U : 0U);
    const std::uint32_t normal = (mag << 13U) + (112U << 23U);
    const std::uint32_t bits = sign | (mag < 0x400U ? tiny_bits : (mag >= 0x7c00U ? special : normal));
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

#ifdef __CUDACC__
// One element of an affine Q5_1 block for row gathers. The two half
// operands are widened exactly, with a separate multiply and add.
__device__ __forceinline__ float q5_1_element(const std::uint8_t* block, unsigned element) {
    const unsigned packed = block[8U + element % 16U];
    const unsigned low = (packed >> (element < 16U ? 0U : 4U)) & 15U;
    const unsigned high = (block[4U + element / 8U] >> (element % 8U)) & 1U;
    return __fadd_rn(__fmul_rn(fp16(u16(block)), static_cast<float>(low | (high << 4U))), fp16(u16(block + 2)));
}
#endif

QQ_HD float bf16(std::uint16_t h) {
    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16U;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
QQ_HD std::uint8_t ksigns(unsigned i) {
    unsigned p = i;  // popcount parity of the 7 bits
    p ^= p >> 4U; p ^= p >> 2U; p ^= p >> 1U;
    return static_cast<std::uint8_t>(i | ((p & 1U) << 7U));
}
QQ_HD void scale_min_k4(int j, const std::uint8_t* q, std::uint8_t* d, std::uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = static_cast<std::uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}
QQ_HD std::uint8_t grid_byte(std::uint64_t g, unsigned j) { return static_cast<std::uint8_t>((g >> (8U * j)) & 255U); }
}  // namespace detail

// The 32 values of sub-group `sub` of one block (x = block start).
QQ_HD void decode_group(std::uint32_t t, const std::uint8_t* x, unsigned sub, float* y) {
    using namespace detail;
    switch (t) {
    case t_f32: for (int j = 0; j < 32; ++j) std::memcpy(&y[j], x + 4 * j, 4); return;
    case t_f16: for (int j = 0; j < 32; ++j) y[j] = fp16(u16(x + 2 * j)); return;
    case t_bf16: for (int j = 0; j < 32; ++j) y[j] = bf16(u16(x + 2 * j)); return;
    case t_q8_0: {
        const float d = fp16(u16(x));
        for (int j = 0; j < 32; ++j) y[j] = static_cast<std::int8_t>(x[2 + j]) * d;
        return;
    }
    case t_q4_0: {
        const float d = fp16(u16(x)); const std::uint8_t* qs = x + 2;
        for (int j = 0; j < 16; ++j) { const int x0 = (qs[j] & 0x0F) - 8, x1 = (qs[j] >> 4) - 8; y[j] = static_cast<float>(x0) * d; y[j + 16] = static_cast<float>(x1) * d; }
        return;
    }
    case t_q5_0: {
        const float d = fp16(u16(x)); const std::uint32_t qh = u32(x + 2); const std::uint8_t* qs = x + 6;
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10, xh_1 = ((qh >> (j + 12))) & 0x10;
            const std::int32_t x0 = ((qs[j] & 0x0F) | xh_0) - 16, x1 = ((qs[j] >> 4) | xh_1) - 16;
            y[j] = static_cast<float>(x0) * d; y[j + 16] = static_cast<float>(x1) * d;
        }
        return;
    }
    case t_q5_1: {
        const float d = fp16(u16(x)), m = fp16(u16(x + 2)); const std::uint32_t qh = u32(x + 4); const std::uint8_t* qs = x + 8;
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10, xh_1 = ((qh >> (j + 12))) & 0x10;
            const int x0 = (qs[j] & 0x0F) | xh_0, x1 = (qs[j] >> 4) | xh_1;
            const float p0 = static_cast<float>(x0) * d, p1 = static_cast<float>(x1) * d;   // no contraction: x * d, then + m
            y[j] = p0 + m; y[j + 16] = p1 + m;
        }
        return;
    }
    case t_iq4_nl: {
        const float d = fp16(u16(x)); const std::uint8_t* qs = x + 2;
        for (int j = 0; j < 16; ++j) { y[j] = d * static_cast<float>(kvalue(qs[j] & 0xf)); y[j + 16] = d * static_cast<float>(kvalue(qs[j] >> 4)); }
        return;
    }
    case t_q2_0: {  // fp16 d, 16 bytes of 2-bit codes, value (q - 1) * d; 64 values = 2 sub-groups
        const float d = fp16(u16(x));
        for (int k = 0; k < 32; ++k) {
            const int j = static_cast<int>(32 * sub) + k;
            const std::uint8_t q = (x[2 + j / 4] >> ((j % 4) * 2)) & 0x03;
            y[k] = (static_cast<int>(q) - 1) * d;
        }
        return;
    }
    case t_q2_k: {
        const float d = fp16(u16(x + 80)), dmin = fp16(u16(x + 82));
        const unsigned half = sub / 4, shift = 2 * (sub % 4);
        const std::uint8_t* q = x + 16 + 32 * half;
        const std::uint8_t sc0 = x[8 * half + 2 * (sub % 4)], sc1 = x[8 * half + 2 * (sub % 4) + 1];
        const float dl0 = d * static_cast<float>(sc0 & 15U), ml0 = dmin * static_cast<float>(sc0 >> 4U);
        const float dl1 = d * static_cast<float>(sc1 & 15U), ml1 = dmin * static_cast<float>(sc1 >> 4U);
        for (int l = 0; l < 16; ++l) {
            const float p0 = dl0 * static_cast<float>((q[l] >> shift) & 3U);
            const float p1 = dl1 * static_cast<float>((q[16 + l] >> shift) & 3U);
            y[l] = p0 - ml0;
            y[16 + l] = p1 - ml1;
        }
        return;
    }
    case t_q3_k: {
        const float d_all = fp16(u16(x + 108));
        const unsigned half = sub / 4, shift = 2 * (sub % 4);
        const std::uint8_t m = static_cast<std::uint8_t>(1U << sub);
        const std::uint8_t* q = x + 32 + 32 * half;
        const std::uint8_t* hm = x;
        const std::uint8_t* sc = x + 96;
        const unsigned is0 = 2 * sub, is1 = is0 + 1;
        const unsigned lo0 = is0 < 8 ? (sc[is0] & 0x0FU) : (sc[is0 - 8] >> 4U);
        const unsigned hi0 = (sc[8 + (is0 & 3U)] >> (2U * (is0 >> 2U))) & 3U;
        const unsigned lo1 = is1 < 8 ? (sc[is1] & 0x0FU) : (sc[is1 - 8] >> 4U);
        const unsigned hi1 = (sc[8 + (is1 & 3U)] >> (2U * (is1 >> 2U))) & 3U;
        const float dl0 = d_all * static_cast<float>(static_cast<int>(lo0 | (hi0 << 4U)) - 32);
        const float dl1 = d_all * static_cast<float>(static_cast<int>(lo1 | (hi1 << 4U)) - 32);
        for (int l = 0; l < 16; ++l) {
            const int q0 = static_cast<int>((q[l] >> shift) & 3U) - ((hm[l] & m) ? 0 : 4);
            const int q1 = static_cast<int>((q[16 + l] >> shift) & 3U) - ((hm[16 + l] & m) ? 0 : 4);
            y[l] = dl0 * static_cast<float>(q0);
            y[16 + l] = dl1 * static_cast<float>(q1);
        }
        return;
    }
    case t_q4_k: {
        const std::uint8_t* q = x + 16 + 32 * (sub / 2);
        const float d = fp16(u16(x)), min = fp16(u16(x + 2));
        std::uint8_t sc, m;
        scale_min_k4(static_cast<int>(sub), x + 4, &sc, &m);
        const float d1 = d * sc, m1 = min * m;
        for (int l = 0; l < 32; ++l) { const float p = d1 * ((sub & 1) ? (q[l] >> 4) : (q[l] & 0xF)); y[l] = p - m1; }
        return;
    }
    case t_q5_k: {
        const std::uint8_t* ql = x + 48 + 32 * (sub / 2); const std::uint8_t* qh = x + 16;
        const float d = fp16(u16(x)), min = fp16(u16(x + 2));
        std::uint8_t sc, m;
        scale_min_k4(static_cast<int>(sub), x + 4, &sc, &m);
        const float d1 = d * sc, m1 = min * m;
        const std::uint8_t u = static_cast<std::uint8_t>(1U << sub);
        for (int l = 0; l < 32; ++l) {
            const int v = ((sub & 1) ? (ql[l] >> 4) : (ql[l] & 0xF)) + (qh[l] & u ? 16 : 0);
            const float p = d1 * static_cast<float>(v);
            y[l] = p - m1;
        }
        return;
    }
    case t_q6_k: {
        const float d = fp16(u16(x + 208));
        const unsigned h = sub / 4, k = sub % 4;
        const std::uint8_t* ql = x + 64 * h + ((k & 1) ? 32 : 0);
        const std::uint8_t* qh = x + 128 + 32 * h;
        const auto* sc = reinterpret_cast<const std::int8_t*>(x + 192 + 8 * h);
        for (int l = 0; l < 32; ++l) {
            const int lo = (k >= 2) ? (ql[l] >> 4) : (ql[l] & 0xF);
            const std::int8_t q = static_cast<std::int8_t>(static_cast<std::int8_t>(lo | (((qh[l] >> (2 * k)) & 3) << 4)) - 32);
            const float ds = d * sc[l / 16 + 2 * k];
            y[l] = ds * q;
        }
        return;
    }
    case t_iq4_xs: {
        const float d = fp16(u16(x)); const std::uint16_t scales_h = u16(x + 2); const std::uint8_t* scales_l = x + 4;
        const std::uint8_t* qs = x + 8 + 16 * sub;
        const int ls = ((scales_l[sub / 2] >> 4 * (sub % 2)) & 0xf) | (((scales_h >> 2 * sub) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        for (int j = 0; j < 16; ++j) { y[j] = dl * static_cast<float>(kvalue(qs[j] & 0xf)); y[j + 16] = dl * static_cast<float>(kvalue(qs[j] >> 4)); }
        return;
    }
    case t_iq2_xxs: {
        const float d = fp16(u16(x));
        const std::uint8_t* qs = x + 2 + 8 * sub;
        const std::uint32_t aux1 = u32(qs + 4);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const std::uint8_t signs = ksigns((aux1 >> (7 * l)) & 127);
            const std::uint64_t g = iq2xxs_grid(qs[l]);
            for (int j = 0; j < 8; ++j) {
                const float p = db * static_cast<float>(grid_byte(g, j));
                y[8 * l + j] = p * (signs & (1U << j) ? -1.f : 1.f);
            }
        }
        return;
    }
    case t_iq2_s: {
        const float d = fp16(u16(x));
        const std::uint8_t* qs = x + 2 + 4 * sub; const std::uint8_t* qh = x + 66; const std::uint8_t* scales = x + 74;
        const std::uint8_t* signs = x + 2 + 32 + 4 * sub;
        float db[2];
        db[0] = d * (0.5f + (scales[sub] & 0xf)) * 0.25f;
        db[1] = d * (0.5f + (scales[sub] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const float dl = db[l / 2];
            const std::uint64_t g = iq2s_grid(qs[l] | (qh[sub] << (8 - 2 * l) & 0x300));
            for (int j = 0; j < 8; ++j) { const float p = dl * grid_byte(g, j); y[8 * l + j] = p * (signs[l] & (1U << j) ? -1.f : 1.f); }
        }
        return;
    }
    case t_iq3_xxs: {
        const float d = fp16(u16(x));
        const std::uint8_t* qs = x + 2 + 8 * sub;
        const std::uint32_t aux32 = u32(x + 2 + 64 + 4 * sub);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const std::uint8_t signs = ksigns((aux32 >> 7 * l) & 127);
            const std::uint32_t g1 = iq3xxs_grid(qs[2 * l + 0]), g2 = iq3xxs_grid(qs[2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                const float p1 = db * grid_byte(g1, j), p2 = db * grid_byte(g2, j);
                y[8 * l + j + 0] = p1 * (signs & (1U << (j + 0)) ? -1.f : 1.f);
                y[8 * l + j + 4] = p2 * (signs & (1U << (j + 4)) ? -1.f : 1.f);
            }
        }
        return;
    }
    case t_iq3_s: {
        const float d = fp16(u16(x));
        const std::uint8_t* qs = x + 2 + 8 * sub; const std::uint8_t qh = x[66 + sub];
        const std::uint8_t* signs = x + 74 + 4 * sub; const std::uint8_t sb = x[106 + sub / 2];
        const float db = d * static_cast<float>(1 + 2 * ((sub & 1) ? (sb >> 4) : (sb & 0xf)));
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t g1 = iq3s_grid(qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 256));
            const std::uint32_t g2 = iq3s_grid(qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256));
            for (int j = 0; j < 4; ++j) {
                const float p1 = db * grid_byte(g1, j), p2 = db * grid_byte(g2, j);
                y[8 * l + j + 0] = p1 * (signs[l] & (1U << (j + 0)) ? -1.f : 1.f);
                y[8 * l + j + 4] = p2 * (signs[l] & (1U << (j + 4)) ? -1.f : 1.f);
            }
        }
        return;
    }
    default: for (int j = 0; j < 32; ++j) y[j] = 0.0F; return;
    }
}

// Group g (32 values) of a row of `type` starting at `row`.
QQ_HD void decode_row_group(std::uint32_t t, const std::uint8_t* row, std::uint32_t g, float* y) {
    const Geometry geo = geometry(t);
    const std::uint32_t per = geo.block_elements / 32U;
    decode_group(t, row + static_cast<std::uint64_t>(g / per) * geo.block_bytes, g % per, y);
}

}  // namespace strix::cuda::quant

#include "source.cuh"
#include "strix/weight/registry.hpp"

namespace strix::cuda::weight {

// A row address and its geometry are fixed at launch; the storage type is fixed
// by the source instantiation. The core's accumulation policy stays separate.
struct GgmlView {
    const std::uint8_t* blocks{};
    std::uint64_t row_stride_bytes{}, expert_stride_bytes{};
    std::uint32_t k{}, n{};
};
static_assert(std::is_trivially_copyable_v<GgmlView>);

inline ::strix::weight::Status make_view(const ::strix::weight::WeightView& weight,
                                         const UploadedSlices& uploaded, GgmlView& out) {
    namespace sw = ::strix::weight;
    const auto valid = sw::validate_weight(weight);
    if (!valid) return valid;
    if (weight.shape.rank < 2 || weight.shape.rank > 3)
        return {sw::Error::unsupported_shape, "CUDA source requires matrix or expert matrix"};
    const auto wire = quant::geometry(sw::gguf_type(weight.storage));
    if (!wire.block_elements) return {sw::Error::unsupported_arithmetic, "CUDA scalar source unavailable"};
    const auto k = weight.shape.dims[weight.shape.rank - 1], n = weight.shape.dims[weight.shape.rank - 2];
    if (!k || !n || k > UINT32_MAX || n > UINT32_MAX || k % wire.block_elements)
        return {sw::Error::unsupported_shape, "CUDA source dimensions exceed matrix view"};
    const auto row_bytes = k / wire.block_elements * wire.block_bytes;
    if (n > UINT64_MAX / row_bytes)
        return {sw::Error::unsupported_shape, "CUDA source expert stride overflow"};
    if (!uploaded.payload.data || uploaded.payload.bytes < weight.payload.range.bytes ||
        (reinterpret_cast<std::uintptr_t>(uploaded.payload.data) % (wire.block_bytes == 128 ? 4 : 2)))
        return {sw::Error::malformed, "CUDA source upload missing, truncated or misaligned"};
    out = {static_cast<const std::uint8_t*>(uploaded.payload.data), row_bytes, n * row_bytes,
           static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(n)};
    return {sw::Error::ok, {}};
}


template <std::uint32_t Type, class Arch, class Arithmetic>
struct OperandSource<GgmlTag<Type>, NativeScalarTag, Arch, Arithmetic> {
    static_assert(Type == quant::t_f32 || Type == quant::t_f16 || Type == quant::t_bf16 ||
                  Type == quant::t_q4_0 || Type == quant::t_q5_0 || Type == quant::t_q5_1 || Type == quant::t_q8_0 ||
                  Type == quant::t_q2_k || Type == quant::t_q3_k || Type == quant::t_q4_k || Type == quant::t_q5_k ||
                  Type == quant::t_q6_k || Type == quant::t_iq2_xxs || Type == quant::t_iq4_nl || Type == quant::t_q2_0 ||
                  Type == quant::t_iq4_xs || Type == quant::t_iq2_s || Type == quant::t_iq3_xxs ||
                  Type == quant::t_iq3_s, "No CUDA semantic scalar source for this storage");
    using View = GgmlView;
    static constexpr unsigned group_k = 32, alignment = Type == 0 ? 4 : 2, shared_bytes = 0;
    static constexpr bool has_input_transform = false, has_output_transform = false;
    static ::strix::weight::Status validate(const ::strix::weight::WeightView& w, const LaunchShape& shape) {
        namespace sw = ::strix::weight;
        if (sw::gguf_type(w.storage) != Type) return {sw::Error::unknown_format, "CUDA source storage differs"};
        if (!quant::geometry(Type).block_elements) return {sw::Error::unsupported_arithmetic, "CUDA scalar decode unavailable"};
        if (w.shape.rank < 2 || w.shape.rank > 3 ||
            shape.k != w.shape.dims[w.shape.rank - 1] || shape.n != w.shape.dims[w.shape.rank - 2] ||
            shape.k == 0 || shape.k % quant::geometry(Type).block_elements ||
            shape.n == 0 || shape.k > UINT32_MAX || shape.n > UINT32_MAX)
            return {sw::Error::unsupported_shape, "CUDA source requires whole storage blocks"};
        return sw::validate_weight(w);
    }
    STRIX_CUDA_WEIGHT_HD static void group(const View& view, std::uint64_t row, std::uint64_t group_index, float* out) {
        quant::decode_row_group(Type, view.blocks + row * view.row_stride_bytes,
                                static_cast<std::uint32_t>(group_index), out);
    }
    STRIX_CUDA_WEIGHT_HD static float scalar(const View& view, std::uint64_t row, std::uint64_t k) {
        float decoded[32];
        group(view, row, k / 32, decoded);
        return decoded[k % 32];
    }
};

} // namespace strix::cuda::weight
